"""
Module: src.data.market_data
Description: Downloads and caches 2021-2025 historical stock prices, US
             Treasury rates, and volatility metrics in Parquet format for the
             2022-2025 backtest window.
"""

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

try:
    from thetadata import ThetaClient
    from thetadata.errors import AuthenticationError, NoDataFoundError

    THETADATA_SDK_AVAILABLE = True
except ImportError:
    ThetaClient = None  # type: ignore[assignment,misc]
    AuthenticationError = Exception  # type: ignore[assignment,misc]
    NoDataFoundError = Exception  # type: ignore[assignment,misc]
    THETADATA_SDK_AVAILABLE = False

logger = logging.getLogger(__name__)

# Backtest date boundaries (2021 is loaded as a warm-up window for rolling volatility)
BACKTEST_START_DATE = "2021-01-01"
ANALYSIS_START_DATE = "2022-01-01"
ANALYSIS_END_DATE = "2025-12-31"

# Calendar and rolling window constants
TRADING_DAYS_PER_YEAR = 252
SIX_MONTH_TRADING_DAYS = 126
MIN_ROLLING_VOL_PERIODS = 60
DAYS_IN_CALENDAR_YEAR = 365

# Benchmark tickers and local cache directories
TREASURY_BILL_TICKER = "^IRX"
BENCHMARK_INDEX_TICKER = "^GSPC"
BENCHMARK_VIX_TICKER = "^VIX"
CACHE_DIRECTORY_PATH = Path("data/raw")
THETADATA_CACHE_DIRECTORY = CACHE_DIRECTORY_PATH / "thetadata"
PANDAS_BACKEND_NAME = "pandas"

# Dividend normalization constants
DEFAULT_DIVIDEND_YIELD = 0.0
MAX_PLAUSIBLE_DECIMAL_DIVIDEND = 0.25
PERCENT_TO_DECIMAL_DIVISOR = 100.0
DIVIDEND_ROUND_DECIMALS = 6

# Volatility Risk Premium (VRP) and ThetaData overlay constants
DEFAULT_TERM_STRUCTURE_BETA = 0.65
MIN_PLAUSIBLE_VRP_RATIO = 0.85
MAX_PLAUSIBLE_VRP_RATIO = 1.50
DEFAULT_BARRIER_SKEW_MULTIPLIER = 1.15
DEFAULT_FALLBACK_DUAL_DELTA = -0.18
MIN_VALID_OPRA_IV = 0.05
VRP_BLEND_WEIGHT = 0.65
OPRA_BLEND_WEIGHT = 0.35
ZERO_FLOAT = 0.0


@dataclass(frozen=True)
class HistoricalAssetData:
    """
    Holds a stock's daily historical dataset alongside its dividend yield.

    Attributes:
        ticker: Stock ticker symbol.
        prices: Daily DataFrame with close prices, volatilities, and rates.
        dividend_yield: Annual continuous dividend yield as a decimal.
    """

    ticker: str
    prices: pd.DataFrame
    dividend_yield: float


class HistoricalMarketDataProvider:
    """
    Fetches, caches, and aligns daily stock prices, rates, and volatility series.

    Why: Combining daily Treasury rates and VRP-adjusted volatility with stock
    prices avoids using outdated static assumptions during multi-year backtests.
    """

    def __init__(self, cache_dir: Path = CACHE_DIRECTORY_PATH) -> None:
        self.cache_dir = cache_dir
        self._thetadata_cache_dir = cache_dir / "thetadata"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._thetadata_cache_dir.mkdir(parents=True, exist_ok=True)
        self._theta_client: Optional[ThetaClient] = None

    def _get_cache_path(self, ticker: str) -> Path:
        """Returns the Parquet path for a stock's cached price and rate history."""
        return self.cache_dir / f"{ticker.upper()}_dynamic_2021_2025.parquet"

    def _get_vrp_cache_path(self) -> Path:
        """Returns the Parquet path for the cached market VRP ratio series."""
        return self.cache_dir / "MARKET_VRP_BENCHMARK_2021_2025.parquet"

    def _get_thetadata_skew_cache_path(self, ticker: str) -> Path:
        """Returns the Parquet path for any locally saved ThetaData skew snapshots."""
        return (
            self._thetadata_cache_dir
            / f"{ticker.upper()}_thetadata_iv_skew.parquet"
        )

    def _get_or_create_theta_client(self) -> Optional[ThetaClient]:
        """
        Creates or reuses a ThetaClient gRPC session as a backup price source.

        Why: Allows falling back to ThetaData equity EOD prices if Yahoo Finance
        temporarily fails or rate-limits requests.
        """
        if not THETADATA_SDK_AVAILABLE:
            return None
        if self._theta_client is not None:
            return self._theta_client

        try:
            self._theta_client = ThetaClient(dataframe_type=PANDAS_BACKEND_NAME)
            return self._theta_client
        except Exception as exc:
            logger.warning("ThetaClient initialization notice in market_data: %s", exc)
            return None

    @staticmethod
    def _standardize_dividend_yield(raw_yield: Optional[float]) -> float:
        """
        Converts a raw dividend yield value into decimal format (e.g., 0.015).

        Why: Yahoo Finance sometimes returns percentage values (e.g., 1.5) instead
        of decimals (0.015); values above 25% are divided by 100 to normalize them.
        """
        if raw_yield is None or raw_yield <= ZERO_FLOAT:
            return DEFAULT_DIVIDEND_YIELD

        if raw_yield > MAX_PLAUSIBLE_DECIMAL_DIVIDEND:
            return float(raw_yield / PERCENT_TO_DECIMAL_DIVISOR)

        return float(raw_yield)

    def _fetch_equity_history_with_fallback(self, symbol: str) -> pd.DataFrame:
        """
        Downloads daily stock prices from Yahoo Finance, with ThetaData as fallback.

        Why: Prevents dataset builds from failing if Yahoo Finance drops a ticker.
        """
        try:
            yf_df = yf.Ticker(symbol).history(
                start=BACKTEST_START_DATE,
                end=ANALYSIS_END_DATE,
            )
            if not yf_df.empty and "Close" in yf_df.columns:
                return yf_df
        except Exception as yf_err:
            logger.warning(
                "yfinance failed for '%s', trying ThetaData EOD: %s",
                symbol,
                yf_err,
            )

        client = self._get_or_create_theta_client()
        if client is None:
            raise ValueError(
                f"No price data found for '{symbol}' via yfinance and "
                "ThetaClient is unavailable."
            )

        try:
            start_dt = datetime.strptime(BACKTEST_START_DATE, "%Y-%m-%d").date()
            end_dt = datetime.strptime(ANALYSIS_END_DATE, "%Y-%m-%d").date()
            theta_eod = client.stock_history_eod(
                symbol=symbol,
                start_date=start_dt,
                end_date=end_dt,
            )
            if theta_eod is None or theta_eod.empty:
                raise ValueError(
                    f"ThetaClient returned empty EOD history for '{symbol}'."
                )

            df = theta_eod.copy()
            col_map = {str(c).lower(): c for c in df.columns}
            date_col = col_map.get("date") or col_map.get("created") or df.columns[0]
            close_col = col_map.get("close", "close")

            df.index = pd.to_datetime(df[date_col]).dt.tz_localize(None)
            df = df.sort_index()
            df["Close"] = pd.to_numeric(df[close_col], errors="coerce")
            return df.dropna(subset=["Close"])
        except (AuthenticationError, NoDataFoundError) as theta_err:
            raise ValueError(
                f"Failed to fetch equity EOD for '{symbol}' via ThetaData: {theta_err}"
            ) from theta_err

    def _fetch_treasury_rates(self) -> pd.Series:
        """
        Downloads 13-week US Treasury bill yields (^IRX) and converts them to decimals.

        Why: Yahoo quotes ^IRX in percent (e.g., 4.5 for 4.5%), so dividing by 100
        gives the decimal risk-free rate needed for pricing formulas.
        """
        logger.info("Fetching Treasury bill yields (%s)...", TREASURY_BILL_TICKER)
        irx_data = yf.Ticker(TREASURY_BILL_TICKER).history(
            start=BACKTEST_START_DATE,
            end=ANALYSIS_END_DATE,
        )
        if irx_data.empty:
            raise ValueError("No Treasury bill yield data found.")

        rate_series = irx_data["Close"] / PERCENT_TO_DECIMAL_DIVISOR
        rate_series.name = "risk_free_rate"
        rate_series.index = pd.to_datetime(rate_series.index.date)
        return rate_series[~rate_series.index.duplicated(keep="first")]

    def _fetch_market_vrp_series(self, force_reload: bool = False) -> pd.Series:
        """
        Loads or builds the daily market Volatility Risk Premium (VIX / S&P 500 vol).

        Why: Scales historical stock volatility closer to option-implied volatility
        on dates where live option chains are not available.
        """
        vrp_cache_file = self._get_vrp_cache_path()
        if vrp_cache_file.exists() and not force_reload:
            cached_vrp = pd.read_parquet(vrp_cache_file)
            return cached_vrp["vrp_ratio"]

        logger.info(
            "Building market VRP benchmark (%s vs %s)...",
            BENCHMARK_VIX_TICKER,
            BENCHMARK_INDEX_TICKER,
        )

        spx_raw = yf.Ticker(BENCHMARK_INDEX_TICKER).history(
            start=BACKTEST_START_DATE, end=ANALYSIS_END_DATE
        )
        if spx_raw.empty:
            raise ValueError(f"Failed to fetch '{BENCHMARK_INDEX_TICKER}' benchmark.")

        spx_log_ret = np.log(spx_raw["Close"] / spx_raw["Close"].shift(1))
        spx_realized_vol = (
            spx_log_ret.rolling(
                window=TRADING_DAYS_PER_YEAR,
                min_periods=MIN_ROLLING_VOL_PERIODS,
            ).std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        ).bfill()

        vix_raw = yf.Ticker(BENCHMARK_VIX_TICKER).history(
            start=BACKTEST_START_DATE, end=ANALYSIS_END_DATE
        )
        if vix_raw.empty:
            raise ValueError(f"Failed to fetch '{BENCHMARK_VIX_TICKER}' benchmark.")

        vix_decimal = vix_raw["Close"] / PERCENT_TO_DECIMAL_DIVISOR

        spx_realized_vol.index = pd.to_datetime(spx_realized_vol.index.date)
        spx_realized_vol = spx_realized_vol[
            ~spx_realized_vol.index.duplicated(keep="first")
        ]

        vix_decimal.index = pd.to_datetime(vix_decimal.index.date)
        vix_decimal = vix_decimal[~vix_decimal.index.duplicated(keep="first")]

        aligned_df = pd.DataFrame(
            {"spx_realized_vol": spx_realized_vol, "spx_implied_vol": vix_decimal}
        ).dropna()

        # Dampen short-term VIX swings for 1y+ maturities and clip extreme values
        raw_ratio = aligned_df["spx_implied_vol"] / aligned_df["spx_realized_vol"]
        adjusted_ratio = 1.0 + DEFAULT_TERM_STRUCTURE_BETA * (raw_ratio - 1.0)
        vrp_series = adjusted_ratio.clip(
            lower=MIN_PLAUSIBLE_VRP_RATIO, upper=MAX_PLAUSIBLE_VRP_RATIO
        )
        vrp_series.name = "vrp_ratio"

        pd.DataFrame(vrp_series).to_parquet(vrp_cache_file)
        return vrp_series

    def _calculate_metrics_and_merge(
        self,
        price_df: pd.DataFrame,
        rate_series: pd.Series,
        vrp_series: pd.Series,
    ) -> pd.DataFrame:
        """
        Computes rolling returns and volatilities, then joins rates and VRP ratios.

        Why: Calculating 6-month returns and 1-year volatility on the full 2021-2025
        frame before slicing to 2022 prevents missing or zero values in early 2022.
        """
        transformed_df = price_df.copy()

        transformed_df["log_return"] = np.log(
            transformed_df["Close"] / transformed_df["Close"].shift(1)
        )
        transformed_df["trailing_6m_return"] = (
            (transformed_df["Close"] / transformed_df["Close"].shift(SIX_MONTH_TRADING_DAYS))
            - 1.0
        ).bfill()
        transformed_df["rolling_volatility"] = (
            transformed_df["log_return"]
            .rolling(
                window=TRADING_DAYS_PER_YEAR,
                min_periods=MIN_ROLLING_VOL_PERIODS,
            )
            .std()
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        ).bfill()

        transformed_df.index = pd.to_datetime(transformed_df.index.date)
        transformed_df = transformed_df[
            ~transformed_df.index.duplicated(keep="first")
        ]

        merged_df = (
            transformed_df.join(rate_series, how="left").join(vrp_series, how="left")
        )
        merged_df["risk_free_rate"] = merged_df["risk_free_rate"].ffill().bfill()
        merged_df["vrp_ratio"] = merged_df["vrp_ratio"].ffill().bfill()

        merged_df["proxy_implied_volatility"] = (
            merged_df["rolling_volatility"] * merged_df["vrp_ratio"]
        )
        merged_df["barrier_skew_volatility"] = (
            merged_df["proxy_implied_volatility"] * DEFAULT_BARRIER_SKEW_MULTIPLIER
        )
        merged_df["barrier_vanna"] = ZERO_FLOAT
        merged_df["barrier_vomma"] = ZERO_FLOAT
        merged_df["barrier_dual_delta"] = DEFAULT_FALLBACK_DUAL_DELTA

        return merged_df

    @staticmethod
    def _ensure_derived_columns_present(df: pd.DataFrame) -> Tuple[pd.DataFrame, bool]:
        """
        Adds missing derived columns to older cached Parquet files if needed.

        Why: Keeps previously downloaded Parquet files compatible without forcing
        a full re-download from Yahoo Finance.
        """
        upgraded = df.copy()
        was_modified = False

        if "trailing_6m_return" not in upgraded.columns:
            upgraded["trailing_6m_return"] = (
                (upgraded["Close"] / upgraded["Close"].shift(SIX_MONTH_TRADING_DAYS))
                - 1.0
            ).bfill()
            was_modified = True

        if "barrier_skew_volatility" not in upgraded.columns:
            upgraded["barrier_skew_volatility"] = (
                upgraded["proxy_implied_volatility"] * DEFAULT_BARRIER_SKEW_MULTIPLIER
            )
            was_modified = True

        for col_name, default_val in (
            ("barrier_vanna", ZERO_FLOAT),
            ("barrier_vomma", ZERO_FLOAT),
            ("barrier_dual_delta", DEFAULT_FALLBACK_DUAL_DELTA),
        ):
            if col_name not in upgraded.columns:
                upgraded[col_name] = default_val
                was_modified = True

        return upgraded, was_modified

    def _overlay_cached_thetadata_opra_metrics(
        self,
        symbol: str,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Blends any locally saved ThetaData implied volatilities and Greeks into df.

        Why: If ThetaData snapshots were saved during earlier sessions, incorporating
        them refines the fallback VRP volatility estimate on those matching dates.
        """
        enriched_df = df.copy()
        theta_cache = self._get_thetadata_skew_cache_path(symbol)
        if not theta_cache.exists():
            return enriched_df

        try:
            theta_df = pd.read_parquet(theta_cache)
            if theta_df.empty:
                return enriched_df

            theta_df = theta_df[~theta_df.index.duplicated(keep="last")].copy()
            theta_df.index = pd.to_datetime(theta_df.index).tz_localize(None)

            common_idx = enriched_df.index.intersection(theta_df.index)
            if common_idx.empty:
                return enriched_df

            vrp_base = enriched_df.loc[
                common_idx, "proxy_implied_volatility"
            ].astype(float)
            opra_long_col = (
                "iv_atm_360d"
                if "iv_atm_360d" in theta_df.columns
                else "atm_implied_vol"
            )
            opra_atm = pd.to_numeric(
                theta_df.loc[common_idx, opra_long_col], errors="coerce"
            ).fillna(vrp_base)
            opra_atm = np.where(opra_atm > MIN_VALID_OPRA_IV, opra_atm, vrp_base)

            blended_atm = (VRP_BLEND_WEIGHT * vrp_base) + (OPRA_BLEND_WEIGHT * opra_atm)
            enriched_df.loc[common_idx, "proxy_implied_volatility"] = blended_atm
            enriched_df.loc[common_idx, "barrier_skew_volatility"] = (
                blended_atm * DEFAULT_BARRIER_SKEW_MULTIPLIER
            )

            for greek_col in ("barrier_vanna", "barrier_vomma", "barrier_dual_delta"):
                if greek_col in theta_df.columns:
                    enriched_df.loc[common_idx, greek_col] = pd.to_numeric(
                        theta_df.loc[common_idx, greek_col], errors="coerce"
                    ).fillna(ZERO_FLOAT)
        except Exception as exc:
            logger.warning(
                "Could not overlay ThetaData cache for '%s': %s", symbol, exc
            )

        return enriched_df

    def fetch_backtest_dataset(
        self,
        ticker_symbol: str,
        force_reload: bool = False,
    ) -> HistoricalAssetData:
        """
        Loads a stock's 2022-2025 dataset from Parquet cache or builds it online.

        Why: Caching guarantees fast, repeatable backtest runs without depending
        on repeated network calls.
        """
        symbol = ticker_symbol.upper().strip()
        cache_file = self._get_cache_path(symbol)

        cached_df: Optional[pd.DataFrame] = None
        if cache_file.exists() and not force_reload:
            loaded_df = pd.read_parquet(cache_file)
            if "proxy_implied_volatility" in loaded_df.columns:
                cached_df = loaded_df
            else:
                logger.info(
                    "Cache for '%s' is missing VRP columns; rebuilding...", symbol
                )

        if cached_df is not None:
            complete_df, schema_upgraded = self._ensure_derived_columns_present(
                cached_df
            )
            dividend_yield = (
                float(complete_df["dividend_yield"].iloc[0])
                if "dividend_yield" in complete_df.columns
                else DEFAULT_DIVIDEND_YIELD
            )
            if schema_upgraded:
                complete_df.to_parquet(cache_file)
        else:
            logger.info(
                "Building dataset for '%s' (%s to %s)...",
                symbol,
                BACKTEST_START_DATE,
                ANALYSIS_END_DATE,
            )
            equity_history = self._fetch_equity_history_with_fallback(symbol)
            treasury_series = self._fetch_treasury_rates()
            vrp_series = self._fetch_market_vrp_series(force_reload=force_reload)

            complete_df = self._calculate_metrics_and_merge(
                equity_history, treasury_series, vrp_series
            )

            raw_yield = None
            try:
                raw_yield = yf.Ticker(symbol).info.get("dividendYield")
            except Exception:
                raw_yield = None

            dividend_yield = self._standardize_dividend_yield(raw_yield)
            complete_df["dividend_yield"] = dividend_yield
            complete_df.to_parquet(cache_file)
            logger.info("Saved dataset to %s", cache_file)

        complete_df = self._overlay_cached_thetadata_opra_metrics(symbol, complete_df)

        # Slice strictly to the 2022-2025 research period
        analysis_window_df = complete_df.loc[
            complete_df.index
            >= pd.Timestamp(ANALYSIS_START_DATE, tz=complete_df.index.tz)
        ].copy()

        return HistoricalAssetData(
            ticker=symbol,
            prices=analysis_window_df,
            dividend_yield=round(dividend_yield, DIVIDEND_ROUND_DECIMALS),
        )