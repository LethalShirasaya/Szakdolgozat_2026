"""
Module: src.services.thetadata_service
Description: Connects to the ThetaData Python API (gRPC) to fetch historical
             end-of-day option chains, ATM and barrier implied volatilities,
             and option Greeks for BRC pricing.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
import logging
from math import exp, log, sqrt
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from thetadata import ThetaClient
    from thetadata.errors import AuthenticationError, NoDataFoundError

    THETADATA_SDK_AVAILABLE = True
except ImportError:
    ThetaClient = None  # type: ignore[assignment,misc]
    AuthenticationError = Exception  # type: ignore[assignment,misc]
    NoDataFoundError = Exception  # type: ignore[assignment,misc]
    THETADATA_SDK_AVAILABLE = False

from src.data.market_data import CACHE_DIRECTORY_PATH, DAYS_IN_CALENDAR_YEAR

logger = logging.getLogger(__name__)

# Cache directory, SDK backend, and connection check constants
THETADATA_CACHE_SUBDIR = CACHE_DIRECTORY_PATH / "thetadata"
PANDAS_BACKEND_TYPE = "pandas"
HEALTHCHECK_TICKER = "AAPL"

# Alternative ticker formats used by ThetaData for stocks with punctuation
SYMBOL_QUERY_ALIASES: Dict[str, Sequence[str]] = {
    "BRK-B": ("BRK.B", "BRKB", "BRK-B"),
    "GOOGL": ("GOOGL", "GOOG"),
}

# Expiration filtering constants (supports up to ~2.5 year LEAPS)
TARGET_DTE_MIN_DAYS = 20
TARGET_DTE_MAX_DAYS = 950
LEAPS_MONTHLY_FILTER_MIN_DTE = 75
LEAPS_CYCLE_MIN_DTE = 270
LEAPS_CYCLE_MONTHS: Tuple[int, ...] = (1, 3, 6, 9, 12)
THIRD_FRIDAY_MIN_DAY = 15
THIRD_FRIDAY_MAX_DAY = 21
FRIDAY_WEEKDAY_INDEX = 4
MAX_EXPIRATION_CANDIDATES_TO_TRY = 8
DEFAULT_BRC_TENOR_YEARS = 1.50
DEFAULT_BARRIER_RATIO = 0.60
LOOKBACK_CALENDAR_WINDOW_DAYS = 5

# Moneyness, liquidity, and volatility smile cleaning constants
ATM_MONEYNESS_LOW = 0.96
PUT_CALL_SPLIT_MONEYNESS = 1.02
ATM_BASIS_PUT_MIN = 0.97
ATM_BASIS_CALL_MAX = 1.06
MIN_BASIS_GAP_ADJUSTMENT = 0.005
BARRIER_BAND_HALF_WIDTH = 0.045
SMILE_MIN_MONEYNESS = 0.45
SMILE_MAX_MONEYNESS = 1.25
MIN_LIQUID_OPTION_COUNT = 6
NEAREST_STRIKES_FALLBACK_COUNT = 3

MIN_VALID_IMPLIED_VOL = 0.03
MAX_VALID_IMPLIED_VOL = 2.50
MAX_ACCEPTABLE_IV_ERROR = 0.25
MIN_LIQUID_OPTION_MID_PRICE = 0.08
STRIKE_THOUSANDTHS_THRESHOLD = 20.0
STRIKE_THOUSANDTHS_DIVISOR = 1000.0

# Barrier skew lookup and high-volatility damping constants
PATH_ANCHOR_INTERCEPT = 0.22
PATH_ANCHOR_BARRIER_SLOPE = 0.92
PATH_ANCHOR_TENOR_SLOPE = 0.16
PATH_ANCHOR_TENOR_BASE = 1.00
MIN_BARRIER_SKEW_FLOOR = 0.012
DEEP_WING_UPPER_OFFSET = 0.10
HIGH_VOL_REGIME_THRESHOLD = 0.40
HIGH_VOL_DAMPING_SLOPE = 0.81

# Weighted effective volatility: 2/3 barrier IV + 1/3 ATM IV
BOUZOUBAA_BARRIER_WEIGHT = 2.0 / 3.0

# Reference maturities (12M, 18M, 24M) for reporting term structure
TENOR_12M_YEARS = 1.00
TENOR_18M_YEARS = 1.50
TENOR_24M_YEARS = 2.00
TENOR_MATCH_TOLERANCE = 0.05
DTE_12M_TARGET = 365
DTE_18M_TARGET = 548
DTE_24M_TARGET = 730
OFFLINE_IV_12M_SCALE = 0.97
OFFLINE_IV_24M_SCALE = 1.02

# Offline fallback model constants (used when live API is unavailable)
TERM_STRUCTURE_MEAN_REVERSION_KAPPA = 1.15
LONG_RUN_ASYMPTOTIC_VOL_MULT = 1.294
CONTANGO_TAPER_START_VOL = 0.30
CONTANGO_TAPER_END_VOL = 0.55
CRISIS_ASYMPTOTIC_VOL_MULT = 0.92
MIN_INTERP_TENOR_YEARS = 0.25
MIN_VARIANCE_FLOOR = 0.0001
OFFLINE_MIN_SKEW_SPREAD = 0.0125
OFFLINE_SKEW_VAR_FACTOR = 0.35
OFFLINE_DEFAULT_VANNA = -0.0360
OFFLINE_DEFAULT_VOMMA = 0.0120
OFFLINE_DEFAULT_DUAL_DELTA = -0.1800

PARAMETRIC_DOWNSIDE_SKEW_SLOPE = -0.24
PARAMETRIC_UPSIDE_SKEW_SLOPE = -0.05
PARAMETRIC_SMILE_CONVEXITY = 0.14
PARAMETRIC_SMILE_GRID_POINTS = 33

# Extrapolation settings for low barrier levels when deep strikes are missing
SMILE_DEEP_EXTENSION_THRESHOLD = 0.50
SMILE_EXT_STEP = 0.025
SMILE_EXT_END_MARGIN = 0.01
SMILE_EXT_SLOPE_PCT = 16.0
SMILE_EXT_EDGE_CAP_MULT = 1.08
SMILE_EXT_ATM_CAP_MULT = 1.25

GREEK_COLUMNS: Tuple[str, ...] = (
    "delta",
    "gamma",
    "vega",
    "vanna",
    "vomma",
    "dual_delta",
    "volume",
)
DATE_CANDIDATE_COLUMNS: Tuple[str, ...] = ("date", "created", "trade_date")

PERCENT_MULTIPLIER = 100.0
MONTHS_PER_YEAR = 12
UNIT_FLOAT = 1.0
ZERO_FLOAT = 0.0


@dataclass(frozen=True)
class OptionChainSkewSnapshot:
    """
    Stores implied volatility metrics and Greeks extracted for a single date.

    Why: Groups all option-derived inputs needed for BRC pricing and charts
    into one read-only object.
    """

    ticker: str
    trade_date: str
    source: str
    matched_tenor_years: float
    atm_implied_vol: float
    barrier_put_implied_vol: float
    effective_pricing_vol: float
    skew_spread: float
    iv_12m_atm: float
    iv_18m_atm: float
    iv_24m_atm: float
    barrier_vanna: float
    barrier_vomma: float
    barrier_dual_delta: float
    put_call_volume_ratio: float
    expiration_used: str
    dte_days: int


class ThetaDataOptionService:
    """
    Fetches option chains from ThetaData and calculates volatilities for BRC pricing.

    Why: Matches standard long-term (LEAPS) options to the BRC maturity, cleans
    the volatility smile, and falls back to an offline model if the API is unavailable.
    """

    def __init__(
        self,
        cache_dir: Path = THETADATA_CACHE_SUBDIR,
        dotenv_path: Optional[str] = None,
        prefer_live_api: bool = True,
    ) -> None:
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._dotenv_path = dotenv_path
        self._prefer_live_api = prefer_live_api
        self._client: Optional[ThetaClient] = None
        self._is_authenticated: Optional[bool] = None
        self._expiration_cache: Dict[str, List[date]] = {}
        self._resolved_symbols: Dict[str, str] = {}
        self._chain_memory_cache: Dict[Tuple[str, str, str], pd.DataFrame] = {}
        self._snapshot_memory_cache: Dict[
            Tuple[str, str, float, float], OptionChainSkewSnapshot
        ] = {}

    def _get_or_create_client(self) -> Optional[ThetaClient]:
        """
        Creates or reuses the ThetaClient gRPC connection using THETADATA_API_KEY.

        Why: Keeping one shared client avoids reconnecting on every API request.
        """
        if not THETADATA_SDK_AVAILABLE:
            self._is_authenticated = False
            return None

        if self._client is not None:
            return self._client

        try:
            if self._dotenv_path:
                self._client = ThetaClient(
                    dataframe_type=PANDAS_BACKEND_TYPE,
                    dotenv_path=self._dotenv_path,
                )
            else:
                self._client = ThetaClient(dataframe_type=PANDAS_BACKEND_TYPE)
            self._is_authenticated = True
            return self._client
        except AuthenticationError as auth_err:
            logger.warning(
                "ThetaData authentication failed (check THETADATA_API_KEY): %s",
                auth_err,
            )
            self._is_authenticated = False
            return None
        except Exception as exc:
            logger.warning("ThetaData client initialization warning: %s", exc)
            self._is_authenticated = False
            return None

    def check_terminal_online(self, force_recheck: bool = False) -> bool:
        """
        Checks whether the ThetaData gRPC API is authenticated and responding.

        Why: Used by the Streamlit sidebar to show if live option data is available.
        """
        if force_recheck:
            self._client = None
            self._is_authenticated = None

        if self._is_authenticated is not None:
            return self._is_authenticated

        client = self._get_or_create_client()
        if client is None:
            return False

        try:
            exp_list = self._fetch_expirations_for_symbol(HEALTHCHECK_TICKER)
            self._is_authenticated = len(exp_list) > 0
        except Exception:
            self._is_authenticated = False

        return bool(self._is_authenticated)

    def _resolve_opra_symbol(self, ticker: str) -> str:
        """Maps tickers with punctuation (like BRK-B) to the format ThetaData expects."""
        symbol = ticker.upper().strip()
        if symbol in self._resolved_symbols:
            return self._resolved_symbols[symbol]

        client = self._get_or_create_client()
        if client is None:
            return symbol

        candidates = SYMBOL_QUERY_ALIASES.get(symbol, (symbol,))
        for cand in candidates:
            try:
                df_exp = client.option_list_expirations(symbol=cand)
                if df_exp is not None and not df_exp.empty:
                    self._resolved_symbols[symbol] = cand
                    return cand
            except Exception:
                continue

        self._resolved_symbols[symbol] = symbol
        return symbol

    def _get_skew_cache_path(self, ticker: str) -> Path:
        """Returns the Parquet file path for saving daily skew snapshots."""
        return self._cache_dir / f"{ticker.upper()}_thetadata_iv_skew.parquet"

    def _get_smile_cache_path(
        self,
        ticker: str,
        trade_date_str: str,
        tenor_years: float = DEFAULT_BRC_TENOR_YEARS,
    ) -> Path:
        """Returns the Parquet file path for caching one date's volatility smile."""
        clean_date = trade_date_str.replace("-", "")
        tenor_months = int(round(tenor_years * MONTHS_PER_YEAR))
        return (
            self._cache_dir
            / f"{ticker.upper()}_{clean_date}_{tenor_months}M_smile.parquet"
        )

    @staticmethod
    def calculate_bouzoubaa_skew_iv(
        atm_iv: float,
        barrier_iv: float,
        barrier_weight: float = BOUZOUBAA_BARRIER_WEIGHT,
    ) -> float:
        """
        Calculates the weighted effective volatility (1/3 ATM IV + 2/3 barrier IV).

        Why: Down-and-In Put risk is concentrated near the barrier level, so giving
        more weight to the barrier volatility yields more realistic BRC coupons.
        """
        atm_weight = UNIT_FLOAT - barrier_weight
        return float(atm_weight * atm_iv + barrier_weight * barrier_iv)

    @staticmethod
    def interpolate_term_structure_atm_iv(
        short_anchor_iv: float,
        tenor_years: float,
        observed_leaps_atm_iv: float = ZERO_FLOAT,
        kappa: float = TERM_STRUCTURE_MEAN_REVERSION_KAPPA,
    ) -> float:
        """
        Estimates long-term (LEAPS) ATM volatility for a given maturity when offline.

        Why: Short-term volatility differs from 1-2 year option volatility, so this
        scales the volatility up in calm markets and gently down during high-vol spikes.
        """
        if observed_leaps_atm_iv > MIN_VALID_IMPLIED_VOL:
            return float(observed_leaps_atm_iv)

        eff_tenor = max(MIN_INTERP_TENOR_YEARS, float(tenor_years))

        if short_anchor_iv <= CONTANGO_TAPER_START_VOL:
            asymp_mult = LONG_RUN_ASYMPTOTIC_VOL_MULT
        elif short_anchor_iv >= CONTANGO_TAPER_END_VOL:
            asymp_mult = CRISIS_ASYMPTOTIC_VOL_MULT
        else:
            taper_ratio = (short_anchor_iv - CONTANGO_TAPER_START_VOL) / (
                CONTANGO_TAPER_END_VOL - CONTANGO_TAPER_START_VOL
            )
            asymp_mult = LONG_RUN_ASYMPTOTIC_VOL_MULT - taper_ratio * (
                LONG_RUN_ASYMPTOTIC_VOL_MULT - CRISIS_ASYMPTOTIC_VOL_MULT
            )

        long_asymp_vol = short_anchor_iv * asymp_mult
        short_var = short_anchor_iv ** 2
        long_var = long_asymp_vol ** 2
        decay = (UNIT_FLOAT - exp(-kappa * eff_tenor)) / (kappa * eff_tenor)

        integrated_var = long_var + (short_var - long_var) * decay
        return float(sqrt(max(MIN_VARIANCE_FLOOR, integrated_var)))

    def _fetch_expirations_for_symbol(self, ticker: str) -> List[date]:
        """
        Fetches and caches all available option expiration dates for a ticker.

        Why: Downloading the list once per stock makes maturity matching fast.
        """
        symbol = ticker.upper().strip()
        if symbol in self._expiration_cache:
            return self._expiration_cache[symbol]

        client = self._get_or_create_client()
        if client is None:
            return []

        query_sym = self._resolve_opra_symbol(symbol)
        try:
            df_exp = client.option_list_expirations(symbol=query_sym)
            if df_exp is None or df_exp.empty:
                return []

            col_name = (
                "expiration"
                if "expiration" in df_exp.columns
                else df_exp.columns[-1]
            )
            parsed_dates = (
                pd.to_datetime(df_exp[col_name], errors="coerce")
                .dt.date.dropna()
                .unique()
                .tolist()
            )
            sorted_dates = sorted(parsed_dates)
            self._expiration_cache[symbol] = sorted_dates
            return sorted_dates
        except (AuthenticationError, NoDataFoundError) as err:
            logger.info("ThetaData expiration lookup notice (%s): %s", symbol, err)
            return []
        except Exception as exc:
            logger.warning("Unexpected error listing expirations (%s): %s", symbol, exc)
            return []

    @staticmethod
    def _is_standard_monthly_or_leaps_expiration(exp_dt: date) -> bool:
        """
        Checks if an expiration date falls on the 3rd Friday of the month.

        Why: Weekly options are only listed shortly before expiry, so keeping
        standard monthly/LEAPS dates avoids selecting contracts that did not
        exist on the historical fixing date.
        """
        return (
            THIRD_FRIDAY_MIN_DAY <= exp_dt.day <= THIRD_FRIDAY_MAX_DAY
            and exp_dt.weekday() == FRIDAY_WEEKDAY_INDEX
        )

    def _rank_candidate_expirations(
        self,
        ticker: str,
        trade_dt: date,
        target_dte_days: int,
    ) -> List[Tuple[date, int]]:
        """
        Finds and ranks standard option expirations closest to target_dte_days.

        Why: Not every monthly expiry is listed 1-2 years ahead, so testing the
        closest standard dates in order helps find an actively traded chain.
        """
        expirations = self._fetch_expirations_for_symbol(ticker)
        if not expirations:
            return []

        candidates: List[Tuple[int, date, int]] = []
        for exp_dt in expirations:
            dte = (exp_dt - trade_dt).days
            if not (TARGET_DTE_MIN_DAYS <= dte <= TARGET_DTE_MAX_DAYS):
                continue

            if (
                target_dte_days >= LEAPS_MONTHLY_FILTER_MIN_DTE
                and not self._is_standard_monthly_or_leaps_expiration(exp_dt)
            ):
                continue

            if (
                target_dte_days >= LEAPS_CYCLE_MIN_DTE
                and exp_dt.month not in LEAPS_CYCLE_MONTHS
            ):
                continue

            candidates.append((abs(dte - target_dte_days), exp_dt, dte))

        candidates.sort(key=lambda item: item[0])
        return [
            (exp_dt, dte)
            for _, exp_dt, dte in candidates[:MAX_EXPIRATION_CANDIDATES_TO_TRY]
        ]

    def _query_live_expiration_chain(
        self,
        ticker: str,
        trade_dt: date,
        exp_dt: date,
        spot_price: float,
    ) -> pd.DataFrame:
        """
        Downloads one end-of-day option chain from ThetaData for a single expiration.

        Why: Fetches all strikes in one API call and looks back up to 5 days if
        trade_dt was a market holiday or had no quotes.
        """
        symbol = ticker.upper().strip()
        trade_date_str = trade_dt.strftime("%Y-%m-%d")
        exp_str = exp_dt.strftime("%Y-%m-%d")
        mem_key = (symbol, trade_date_str, exp_str)

        if mem_key in self._chain_memory_cache:
            return self._chain_memory_cache[mem_key]

        client = self._get_or_create_client()
        if client is None:
            return pd.DataFrame()

        query_sym = self._resolve_opra_symbol(symbol)
        raw_df: Optional[pd.DataFrame] = None

        try:
            raw_df = client.option_history_greeks_eod(
                symbol=query_sym,
                expiration=exp_dt,
                strike="*",
                right="both",
                start_date=trade_dt,
                end_date=trade_dt,
            )
            if raw_df is None or raw_df.empty:
                start_lookback = trade_dt - timedelta(
                    days=LOOKBACK_CALENDAR_WINDOW_DAYS
                )
                raw_df = client.option_history_greeks_eod(
                    symbol=query_sym,
                    expiration=exp_dt,
                    strike="*",
                    right="both",
                    start_date=start_lookback,
                    end_date=trade_dt,
                )
        except NoDataFoundError:
            return pd.DataFrame()
        except AuthenticationError as auth_err:
            logger.warning("ThetaData authentication error: %s", auth_err)
            self._is_authenticated = False
            return pd.DataFrame()
        except Exception as exc:
            logger.warning(
                "ThetaData live query notice (%s, exp=%s): %s",
                symbol,
                exp_str,
                exc,
            )
            return pd.DataFrame()

        if raw_df is None or raw_df.empty:
            return pd.DataFrame()

        dte_days = (exp_dt - trade_dt).days
        cleaned_df = self._clean_greeks_chain_dataframe(
            raw_df=raw_df,
            spot_price=spot_price,
            exp_dt=exp_dt,
            dte_days=dte_days,
        )
        if not cleaned_df.empty:
            self._chain_memory_cache[mem_key] = cleaned_df

        return cleaned_df

    def fetch_eod_greeks_chain(
        self,
        ticker: str,
        trade_date_str: str,
        spot_price: float,
        dividend_yield: float = ZERO_FLOAT,
        tenor_years: float = DEFAULT_BRC_TENOR_YEARS,
    ) -> Optional[Tuple[pd.DataFrame, date, int]]:
        """
        Gets the end-of-day option chain and Greeks from the live API or local cache.

        Why: Queries ThetaData over gRPC first and falls back to any previously
        saved single-date smile file when offline.
        """
        _ = dividend_yield
        symbol = ticker.upper().strip()
        trade_dt = datetime.strptime(trade_date_str, "%Y-%m-%d").date()
        target_dte_days = max(
            TARGET_DTE_MIN_DAYS, int(round(tenor_years * DAYS_IN_CALENDAR_YEAR))
        )
        smile_cache = self._get_smile_cache_path(
            symbol, trade_date_str, tenor_years
        )

        # 1. Try ranked 3rd-Friday LEAPS expirations via live gRPC API
        if self._prefer_live_api and self.check_terminal_online():
            candidates = self._rank_candidate_expirations(
                ticker=symbol,
                trade_dt=trade_dt,
                target_dte_days=target_dte_days,
            )
            for exp_dt, dte_days in candidates:
                cleaned_df = self._query_live_expiration_chain(
                    ticker=symbol,
                    trade_dt=trade_dt,
                    exp_dt=exp_dt,
                    spot_price=spot_price,
                )
                if not cleaned_df.empty:
                    cleaned_df.to_parquet(smile_cache, index=False)
                    return cleaned_df, exp_dt, dte_days

        # 2. Reuse locally cached smile if this date was fetched earlier
        if smile_cache.exists():
            try:
                cached_df = pd.read_parquet(smile_cache)
                if not cached_df.empty:
                    exp_str = str(cached_df["expiration"].iloc[0])
                    exp_dt = datetime.strptime(exp_str[:10], "%Y-%m-%d").date()
                    dte_val = int(cached_df["dte_days"].iloc[0])
                    return cached_df, exp_dt, dte_val
            except Exception as exc:
                logger.warning(
                    "Could not read cached smile %s: %s", smile_cache.name, exc
                )

        return None

    def _clean_greeks_chain_dataframe(
        self,
        raw_df: pd.DataFrame,
        spot_price: float,
        exp_dt: date,
        dte_days: int,
    ) -> pd.DataFrame:
        """
        Cleans raw option quotes and builds a smooth smile from puts and calls.

        Why: Drops illiquid or extreme IV quotes, uses puts up to 102% moneyness
        and calls above it, and shifts calls to remove any small jump at 100% ATM.
        """
        df = raw_df.copy()
        df.columns = [str(c).lower() for c in df.columns]

        if "strike" not in df.columns or "implied_vol" not in df.columns:
            return pd.DataFrame()

        # If the 5-day lookback returned multiple days, keep only the latest date
        for date_cand in DATE_CANDIDATE_COLUMNS:
            if date_cand in df.columns:
                sample_val = str(df[date_cand].iloc[0]).strip()
                if not sample_val.isalpha() or len(sample_val) > 6:
                    parsed_d = pd.to_datetime(df[date_cand], errors="coerce")
                    if parsed_d.notna().any():
                        df["_parsed_date"] = parsed_d.dt.strftime("%Y-%m-%d")
                        latest_d = df["_parsed_date"].max()
                        df = df.loc[df["_parsed_date"] == latest_d].copy()
                        break

        df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
        df["implied_vol"] = pd.to_numeric(df["implied_vol"], errors="coerce")

        ref_spot = spot_price
        if "underlying_price" in df.columns:
            u_prices = pd.to_numeric(
                df["underlying_price"], errors="coerce"
            ).dropna()
            valid_u = u_prices[u_prices > ZERO_FLOAT]
            if not valid_u.empty:
                ref_spot = float(valid_u.iloc[-1])

        if df["strike"].median() > ref_spot * STRIKE_THOUSANDTHS_THRESHOLD:
            df["strike"] = df["strike"] / STRIKE_THOUSANDTHS_DIVISOR

        df["moneyness"] = df["strike"] / ref_spot
        df["right_clean"] = df["right"].astype(str).str.lower().str.strip().str[0]

        # Drop very cheap options ($0.01-$0.07) that distort deep OTM volatility
        if "bid" in df.columns and "ask" in df.columns:
            bid_s = pd.to_numeric(df["bid"], errors="coerce").fillna(ZERO_FLOAT)
            ask_s = pd.to_numeric(df["ask"], errors="coerce").fillna(ZERO_FLOAT)
            mid_s = 0.5 * (bid_s + ask_s)
            df["mid_price"] = mid_s
            liquid_mask = mid_s >= MIN_LIQUID_OPTION_MID_PRICE
            if liquid_mask.sum() >= MIN_LIQUID_OPTION_COUNT:
                df = df.loc[liquid_mask].copy()

        valid_mask = (
            (df["moneyness"] >= SMILE_MIN_MONEYNESS)
            & (df["moneyness"] <= SMILE_MAX_MONEYNESS)
            & (df["implied_vol"] >= MIN_VALID_IMPLIED_VOL)
            & (df["implied_vol"] <= MAX_VALID_IMPLIED_VOL)
        )
        if "iv_error" in df.columns:
            iv_err = (
                pd.to_numeric(df["iv_error"], errors="coerce")
                .fillna(ZERO_FLOAT)
                .abs()
            )
            valid_mask = valid_mask & (iv_err <= MAX_ACCEPTABLE_IV_ERROR)

        df = df.loc[valid_mask].copy()
        if df.empty:
            return pd.DataFrame()

        otm_mask = (
            (df["moneyness"] <= PUT_CALL_SPLIT_MONEYNESS)
            & (df["right_clean"] == "p")
        ) | (
            (df["moneyness"] > PUT_CALL_SPLIT_MONEYNESS)
            & (df["right_clean"] == "c")
        )
        otm_df = df.loc[otm_mask].copy()
        if otm_df.empty:
            otm_df = df.copy()

        # Shift OTM calls to match ATM put IV so the smile has no kink near 100%
        atm_puts = otm_df.loc[
            (otm_df["moneyness"] >= ATM_BASIS_PUT_MIN)
            & (otm_df["moneyness"] <= PUT_CALL_SPLIT_MONEYNESS)
            & (otm_df["right_clean"] == "p")
        ]
        near_calls = otm_df.loc[
            (otm_df["moneyness"] > PUT_CALL_SPLIT_MONEYNESS)
            & (otm_df["moneyness"] <= ATM_BASIS_CALL_MAX)
            & (otm_df["right_clean"] == "c")
        ]
        if not atm_puts.empty and not near_calls.empty:
            put_call_basis_gap = float(atm_puts["implied_vol"].median()) - float(
                near_calls["implied_vol"].median()
            )
            if put_call_basis_gap > MIN_BASIS_GAP_ADJUSTMENT:
                call_mask = otm_df["right_clean"] == "c"
                otm_df.loc[call_mask, "implied_vol"] = (
                    otm_df.loc[call_mask, "implied_vol"] + put_call_basis_gap
                )

        for greek_col in GREEK_COLUMNS:
            if greek_col in otm_df.columns:
                otm_df[greek_col] = pd.to_numeric(
                    otm_df[greek_col], errors="coerce"
                ).fillna(ZERO_FLOAT)
            else:
                otm_df[greek_col] = ZERO_FLOAT

        otm_df["expiration"] = exp_dt.strftime("%Y-%m-%d")
        otm_df["dte_days"] = int(dte_days)
        return otm_df.sort_values("strike").reset_index(drop=True)

    @staticmethod
    def _extract_atm_and_barrier_iv_from_chain(
        df_chain: pd.DataFrame,
        barrier_ratio: float,
        tenor_years: float = DEFAULT_BRC_TENOR_YEARS,
    ) -> Tuple[float, float, float, float, float]:
        """
        Extracts ATM IV, barrier put IV, and barrier Greeks from a cleaned chain.

        Why: Evaluates downside skew between the barrier and strike (adjusted for
        tenor) and gently dampens very high volatilities (>40%) to avoid
        overpricing long-dated BRC coupons.
        """
        puts_df = df_chain.loc[df_chain["right_clean"] == "p"].copy()
        if puts_df.empty:
            puts_df = df_chain.copy()

        atm_slice = df_chain.loc[
            (df_chain["moneyness"] >= ATM_MONEYNESS_LOW)
            & (df_chain["moneyness"] <= PUT_CALL_SPLIT_MONEYNESS)
        ]
        if atm_slice.empty:
            atm_slice = df_chain.iloc[
                (df_chain["moneyness"] - UNIT_FLOAT)
                .abs()
                .argsort()[:NEAREST_STRIKES_FALLBACK_COUNT]
            ]
        atm_iv = float(atm_slice["implied_vol"].median())

        tenor_shift = PATH_ANCHOR_TENOR_SLOPE * max(
            ZERO_FLOAT, float(tenor_years) - PATH_ANCHOR_TENOR_BASE
        )
        path_anchor_m = max(
            float(barrier_ratio),
            PATH_ANCHOR_INTERCEPT
            + PATH_ANCHOR_BARRIER_SLOPE * float(barrier_ratio)
            + tenor_shift,
        )

        mid_low = path_anchor_m - BARRIER_BAND_HALF_WIDTH
        mid_high = path_anchor_m + BARRIER_BAND_HALF_WIDTH
        mid_slice = puts_df.loc[
            (puts_df["moneyness"] >= mid_low)
            & (puts_df["moneyness"] <= mid_high)
        ]

        if not mid_slice.empty:
            barrier_path_iv = float(mid_slice["implied_vol"].median())
        else:
            nearest_puts = puts_df.iloc[
                (puts_df["moneyness"] - path_anchor_m)
                .abs()
                .argsort()[:NEAREST_STRIKES_FALLBACK_COUNT]
            ]
            barrier_path_iv = float(nearest_puts["implied_vol"].median())
            mid_slice = nearest_puts

        # Blend in deeper OTM puts if the smile is almost flat at the mid-strike
        if barrier_path_iv < atm_iv + MIN_BARRIER_SKEW_FLOOR:
            deep_wing = puts_df.loc[
                (puts_df["moneyness"] >= barrier_ratio)
                & (puts_df["moneyness"] <= barrier_ratio + DEEP_WING_UPPER_OFFSET)
            ]
            if not deep_wing.empty:
                barrier_path_iv = max(
                    barrier_path_iv,
                    0.5 * atm_iv + 0.5 * float(deep_wing["implied_vol"].median()),
                )
        barrier_path_iv = max(atm_iv + MIN_BARRIER_SKEW_FLOOR, barrier_path_iv)

        # Slightly dampen very high volatility stocks (IV > 40%) for multi-year pricing
        if atm_iv > HIGH_VOL_REGIME_THRESHOLD:
            atm_iv = HIGH_VOL_REGIME_THRESHOLD + HIGH_VOL_DAMPING_SLOPE * (
                atm_iv - HIGH_VOL_REGIME_THRESHOLD
            )
            barrier_path_iv = HIGH_VOL_REGIME_THRESHOLD + HIGH_VOL_DAMPING_SLOPE * (
                barrier_path_iv - HIGH_VOL_REGIME_THRESHOLD
            )

        raw_bar_slice = puts_df.loc[
            (puts_df["moneyness"] >= barrier_ratio - BARRIER_BAND_HALF_WIDTH)
            & (puts_df["moneyness"] <= barrier_ratio + BARRIER_BAND_HALF_WIDTH)
        ]
        greek_slice = raw_bar_slice if not raw_bar_slice.empty else mid_slice

        bar_vanna = float(greek_slice["vanna"].median())
        bar_vomma = float(greek_slice["vomma"].median())
        bar_dual_delta = float(greek_slice["dual_delta"].median())

        return atm_iv, barrier_path_iv, bar_vanna, bar_vomma, bar_dual_delta

    def _fetch_live_reference_tenor_atm_iv(
        self,
        ticker: str,
        trade_dt: date,
        spot_price: float,
        target_dte: int,
        fallback_iv: float,
    ) -> float:
        """Fetches ATM volatility for a reference maturity (12M, 18M, or 24M)."""
        candidates = self._rank_candidate_expirations(
            ticker=ticker,
            trade_dt=trade_dt,
            target_dte_days=target_dte,
        )
        for exp_dt, _ in candidates:
            chain_df = self._query_live_expiration_chain(
                ticker=ticker,
                trade_dt=trade_dt,
                exp_dt=exp_dt,
                spot_price=spot_price,
            )
            if not chain_df.empty:
                atm_iv, _, _, _, _ = self._extract_atm_and_barrier_iv_from_chain(
                    df_chain=chain_df,
                    barrier_ratio=DEFAULT_BARRIER_RATIO,
                )
                return round(atm_iv, 4)

        return fallback_iv

    def _resolve_reference_tenor_ivs(
        self,
        symbol: str,
        trade_dt: date,
        spot_price: float,
        tenor_years: float,
        atm_iv: float,
    ) -> Tuple[float, float, float]:
        """Collects 12M, 18M, and 24M ATM volatilities for term-structure display."""
        if not (self._prefer_live_api and self.check_terminal_online()):
            return (
                round(atm_iv * OFFLINE_IV_12M_SCALE, 4),
                round(atm_iv, 4),
                round(atm_iv * OFFLINE_IV_24M_SCALE, 4),
            )

        iv_12m = (
            atm_iv
            if abs(tenor_years - TENOR_12M_YEARS) < TENOR_MATCH_TOLERANCE
            else self._fetch_live_reference_tenor_atm_iv(
                symbol, trade_dt, spot_price, DTE_12M_TARGET, atm_iv
            )
        )
        iv_18m = (
            atm_iv
            if abs(tenor_years - TENOR_18M_YEARS) < TENOR_MATCH_TOLERANCE
            else self._fetch_live_reference_tenor_atm_iv(
                symbol, trade_dt, spot_price, DTE_18M_TARGET, atm_iv
            )
        )
        iv_24m = (
            atm_iv
            if abs(tenor_years - TENOR_24M_YEARS) < TENOR_MATCH_TOLERANCE
            else self._fetch_live_reference_tenor_atm_iv(
                symbol, trade_dt, spot_price, DTE_24M_TARGET, atm_iv
            )
        )
        return round(iv_12m, 4), round(iv_18m, 4), round(iv_24m, 4)

    def _build_offline_fallback_snapshot(
        self,
        symbol: str,
        trade_date_str: str,
        fallback_atm_vol: float,
        barrier_ratio: float,
        tenor_years: float,
    ) -> OptionChainSkewSnapshot:
        """
        Builds an estimated volatility snapshot when live ThetaData data is unavailable.

        Why: Allows BRC structuring and backtesting to run completely offline.
        """
        tenor_months = int(round(tenor_years * MONTHS_PER_YEAR))
        atm_iv = self.interpolate_term_structure_atm_iv(
            short_anchor_iv=fallback_atm_vol,
            tenor_years=tenor_years,
        )
        downside_dist = max(ZERO_FLOAT, UNIT_FLOAT - barrier_ratio)
        barrier_iv = atm_iv + max(
            OFFLINE_MIN_SKEW_SPREAD,
            OFFLINE_SKEW_VAR_FACTOR * (atm_iv ** 2) * downside_dist,
        )
        eff_iv = self.calculate_bouzoubaa_skew_iv(atm_iv, barrier_iv)
        target_dte = int(round(tenor_years * DAYS_IN_CALENDAR_YEAR))

        return OptionChainSkewSnapshot(
            ticker=symbol,
            trade_date=trade_date_str,
            source=f"Offline Fallback ({tenor_months}M LEAPS Model)",
            matched_tenor_years=tenor_years,
            atm_implied_vol=round(atm_iv, 4),
            barrier_put_implied_vol=round(barrier_iv, 4),
            effective_pricing_vol=round(eff_iv, 4),
            skew_spread=round(barrier_iv - atm_iv, 4),
            iv_12m_atm=round(
                self.interpolate_term_structure_atm_iv(
                    fallback_atm_vol, TENOR_12M_YEARS
                ),
                4,
            ),
            iv_18m_atm=round(
                self.interpolate_term_structure_atm_iv(
                    fallback_atm_vol, TENOR_18M_YEARS
                ),
                4,
            ),
            iv_24m_atm=round(
                self.interpolate_term_structure_atm_iv(
                    fallback_atm_vol, TENOR_24M_YEARS
                ),
                4,
            ),
            barrier_vanna=OFFLINE_DEFAULT_VANNA,
            barrier_vomma=OFFLINE_DEFAULT_VOMMA,
            barrier_dual_delta=OFFLINE_DEFAULT_DUAL_DELTA,
            put_call_volume_ratio=UNIT_FLOAT,
            expiration_used=f"OFFLINE-{tenor_months}M",
            dte_days=target_dte,
        )

    def get_or_compute_skew_snapshot(
        self,
        ticker: str,
        trade_date_str: str,
        spot_price: float,
        fallback_atm_vol: float,
        risk_free_rate: float,
        dividend_yield: float,
        barrier_ratio: float = DEFAULT_BARRIER_RATIO,
        tenor_years: float = DEFAULT_BRC_TENOR_YEARS,
    ) -> OptionChainSkewSnapshot:
        """
        Returns ATM IV, barrier put IV, and effective pricing volatility for a BRC.

        Why: Matches option volatility to the chosen BRC maturity and barrier level,
        falling back to an offline estimate if the live API cannot be reached.
        """
        _ = risk_free_rate
        symbol = ticker.upper().strip()
        mem_key = (
            symbol,
            trade_date_str,
            round(float(barrier_ratio), 3),
            round(float(tenor_years), 3),
        )
        if mem_key in self._snapshot_memory_cache:
            return self._snapshot_memory_cache[mem_key]

        chain_result = self.fetch_eod_greeks_chain(
            ticker=symbol,
            trade_date_str=trade_date_str,
            spot_price=spot_price,
            dividend_yield=dividend_yield,
            tenor_years=tenor_years,
        )

        if chain_result is None:
            return self._build_offline_fallback_snapshot(
                symbol=symbol,
                trade_date_str=trade_date_str,
                fallback_atm_vol=fallback_atm_vol,
                barrier_ratio=barrier_ratio,
                tenor_years=tenor_years,
            )

        df_chain, exp_dt, dte_days = chain_result
        trade_dt = datetime.strptime(trade_date_str, "%Y-%m-%d").date()
        tenor_months = int(round(tenor_years * MONTHS_PER_YEAR))

        (
            atm_iv,
            barrier_iv,
            bar_vanna,
            bar_vomma,
            bar_dual_delta,
        ) = self._extract_atm_and_barrier_iv_from_chain(
            df_chain=df_chain,
            barrier_ratio=barrier_ratio,
            tenor_years=tenor_years,
        )
        eff_bouzoubaa_iv = self.calculate_bouzoubaa_skew_iv(
            atm_iv=atm_iv,
            barrier_iv=barrier_iv,
            barrier_weight=BOUZOUBAA_BARRIER_WEIGHT,
        )
        iv_12m, iv_18m, iv_24m = self._resolve_reference_tenor_ivs(
            symbol=symbol,
            trade_dt=trade_dt,
            spot_price=spot_price,
            tenor_years=tenor_years,
            atm_iv=atm_iv,
        )

        put_vol = float(
            df_chain.loc[df_chain["right_clean"] == "p", "volume"].sum()
        )
        call_vol = float(
            df_chain.loc[df_chain["right_clean"] == "c", "volume"].sum()
        )
        pc_ratio = put_vol / max(UNIT_FLOAT, call_vol)

        snapshot = OptionChainSkewSnapshot(
            ticker=symbol,
            trade_date=trade_date_str,
            source=(
                f"ThetaData Live API ({tenor_months}M LEAPS Exp: "
                f"{exp_dt.strftime('%Y-%m-%d')}, {dte_days}d)"
            ),
            matched_tenor_years=tenor_years,
            atm_implied_vol=round(atm_iv, 4),
            barrier_put_implied_vol=round(barrier_iv, 4),
            effective_pricing_vol=round(eff_bouzoubaa_iv, 4),
            skew_spread=round(barrier_iv - atm_iv, 4),
            iv_12m_atm=iv_12m,
            iv_18m_atm=iv_18m,
            iv_24m_atm=iv_24m,
            barrier_vanna=round(bar_vanna, 4),
            barrier_vomma=round(bar_vomma, 4),
            barrier_dual_delta=round(bar_dual_delta, 4),
            put_call_volume_ratio=round(pc_ratio, 2),
            expiration_used=exp_dt.strftime("%Y-%m-%d"),
            dte_days=dte_days,
        )
        self._snapshot_memory_cache[mem_key] = snapshot
        self._append_snapshot_to_cache(
            self._get_skew_cache_path(symbol), snapshot
        )
        return snapshot

    def _extend_smile_to_deep_barrier(
        self,
        curve_df: pd.DataFrame,
        spot_price: float,
        leaps_atm_vol: float,
    ) -> pd.DataFrame:
        """
        Extends the volatility smile down to 45% moneyness if deep strikes are missing.

        Why: Prevents the plotted smile curve from ending before low BRC barriers
        (50%-60%) on the structuring chart.
        """
        if curve_df.empty:
            return curve_df

        min_observed_m = float(curve_df["moneyness_pct"].min()) / PERCENT_MULTIPLIER
        if min_observed_m <= SMILE_DEEP_EXTENSION_THRESHOLD:
            return curve_df

        leftmost_iv_pct = float(curve_df.iloc[0]["implied_vol_pct"])
        extension_grid = np.arange(
            SMILE_MIN_MONEYNESS,
            min_observed_m - SMILE_EXT_END_MARGIN,
            SMILE_EXT_STEP,
        )
        ext_rows = []

        for m in extension_grid:
            dist_from_edge = min_observed_m - m
            extrapolated_iv_pct = min(
                leftmost_iv_pct + (dist_from_edge * SMILE_EXT_SLOPE_PCT),
                max(
                    leftmost_iv_pct * SMILE_EXT_EDGE_CAP_MULT,
                    leaps_atm_vol * PERCENT_MULTIPLIER * SMILE_EXT_ATM_CAP_MULT,
                ),
            )
            ext_rows.append(
                {
                    "moneyness_pct": round(float(m * PERCENT_MULTIPLIER), 1),
                    "strike": round(float(spot_price * m), 2),
                    "implied_vol_pct": round(float(extrapolated_iv_pct), 2),
                    "vanna": ZERO_FLOAT,
                    "vomma": ZERO_FLOAT,
                    "dual_delta": ZERO_FLOAT,
                    "volume": ZERO_FLOAT,
                }
            )

        if not ext_rows:
            return curve_df

        return (
            pd.concat([pd.DataFrame(ext_rows), curve_df], ignore_index=True)
            .sort_values("moneyness_pct")
            .reset_index(drop=True)
        )

    def _build_parametric_smile_curve(
        self,
        spot_price: float,
        atm_vol: float,
        tenor_years: float,
    ) -> Tuple[pd.DataFrame, str]:
        """Creates a simple parametric volatility smile curve when offline."""
        tenor_months = int(round(tenor_years * MONTHS_PER_YEAR))
        leaps_atm = self.interpolate_term_structure_atm_iv(
            short_anchor_iv=atm_vol,
            tenor_years=tenor_years,
        )
        moneyness_grid = np.linspace(
            SMILE_MIN_MONEYNESS,
            SMILE_MAX_MONEYNESS,
            PARAMETRIC_SMILE_GRID_POINTS,
        )
        rows = []
        for m in moneyness_grid:
            log_m = log(m)
            slope = (
                PARAMETRIC_DOWNSIDE_SKEW_SLOPE
                if m < UNIT_FLOAT
                else PARAMETRIC_UPSIDE_SKEW_SLOPE
            )
            iv_m = leaps_atm * (
                UNIT_FLOAT
                + slope * log_m
                + PARAMETRIC_SMILE_CONVEXITY * (log_m ** 2)
            )
            rows.append(
                {
                    "moneyness_pct": round(float(m * PERCENT_MULTIPLIER), 1),
                    "strike": round(float(spot_price * m), 2),
                    "implied_vol_pct": round(float(iv_m * PERCENT_MULTIPLIER), 2),
                    "vanna": ZERO_FLOAT,
                    "vomma": ZERO_FLOAT,
                    "dual_delta": ZERO_FLOAT,
                    "volume": ZERO_FLOAT,
                }
            )

        return (
            pd.DataFrame(rows),
            f"Offline parametrikus {tenor_months}M LEAPS Put Skew",
        )

    def build_volatility_smile_curve(
        self,
        ticker: str,
        trade_date_str: str,
        spot_price: float,
        atm_vol: float,
        risk_free_rate: float,
        dividend_yield: float,
        tenor_years: float = DEFAULT_BRC_TENOR_YEARS,
    ) -> Tuple[pd.DataFrame, str]:
        """
        Builds the volatility smile DataFrame (45%-125% moneyness) for plotting.

        Why: Uses live ThetaData option quotes when available and falls back to
        an offline curve otherwise.
        """
        _ = risk_free_rate
        symbol = ticker.upper().strip()
        tenor_months = int(round(tenor_years * MONTHS_PER_YEAR))

        chain_result = self.fetch_eod_greeks_chain(
            ticker=symbol,
            trade_date_str=trade_date_str,
            spot_price=spot_price,
            dividend_yield=dividend_yield,
            tenor_years=tenor_years,
        )
        if chain_result is None:
            return self._build_parametric_smile_curve(
                spot_price=spot_price,
                atm_vol=atm_vol,
                tenor_years=tenor_years,
            )

        df_chain, exp_dt, dte = chain_result
        df_plot = df_chain.copy()
        df_plot["moneyness_pct"] = (
            df_plot["moneyness"] * PERCENT_MULTIPLIER
        ).round(1)
        df_plot["implied_vol_pct"] = (
            df_plot["implied_vol"] * PERCENT_MULTIPLIER
        ).round(2)
        df_plot = (
            df_plot.groupby("moneyness_pct", as_index=False)
            .agg(
                {
                    "strike": "first",
                    "implied_vol_pct": "median",
                    "vanna": "median",
                    "vomma": "median",
                    "dual_delta": "median",
                    "volume": "sum",
                }
            )
            .sort_values("moneyness_pct")
        )
        atm_iv_obs = float(df_chain["implied_vol"].median())
        extended_df = self._extend_smile_to_deep_barrier(
            curve_df=df_plot,
            spot_price=spot_price,
            leaps_atm_vol=atm_iv_obs,
        )
        label = (
            f"ThetaData Live API {tenor_months}M LEAPS "
            f"(Exp: {exp_dt.strftime('%Y-%m-%d')}, {dte}d)"
        )
        return extended_df, label

    def _append_snapshot_to_cache(
        self,
        cache_path: Path,
        snapshot: OptionChainSkewSnapshot,
    ) -> None:
        """Saves or updates a single day's skew metrics in the local Parquet cache."""
        new_row = pd.DataFrame(
            [
                {
                    "date": snapshot.trade_date,
                    "ticker": snapshot.ticker,
                    "source": snapshot.source,
                    "atm_implied_vol": snapshot.atm_implied_vol,
                    "barrier_put_implied_vol": snapshot.barrier_put_implied_vol,
                    "effective_pricing_vol": snapshot.effective_pricing_vol,
                    "skew_spread": snapshot.skew_spread,
                    "iv_12m_atm": snapshot.iv_12m_atm,
                    "iv_18m_atm": snapshot.iv_18m_atm,
                    "iv_24m_atm": snapshot.iv_24m_atm,
                    "barrier_vanna": snapshot.barrier_vanna,
                    "barrier_vomma": snapshot.barrier_vomma,
                    "barrier_dual_delta": snapshot.barrier_dual_delta,
                    "put_call_volume_ratio": snapshot.put_call_volume_ratio,
                    "expiration_used": snapshot.expiration_used,
                    "dte_days": snapshot.dte_days,
                }
            ]
        ).set_index("date")

        if cache_path.exists():
            try:
                old_df = pd.read_parquet(cache_path)
                old_df = old_df[old_df.index != snapshot.trade_date]
                combined = pd.concat([old_df, new_row]).sort_index()
            except Exception as exc:
                logger.warning(
                    "Rebuilding skew cache %s after read error: %s",
                    cache_path.name,
                    exc,
                )
                combined = new_row
        else:
            combined = new_row

        combined.to_parquet(cache_path)