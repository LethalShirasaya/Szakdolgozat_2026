"""
Module: scripts.run_thesis_experiment
Description: Builds a diversified 60-contract BRC portfolio (Standard,
             Autocallable, and Issuer Callable), runs backtests across 6
             hedging strategies, performs ablation, placebo, and lead-lag
             checks, and exports CSV tables and 300-DPI figures.
"""

from dataclasses import dataclass
from datetime import date, timedelta
import logging
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats as scipy_stats

    SCIPY_AVAILABLE = True
except ImportError:
    scipy_stats = None
    SCIPY_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Suppress harmless Streamlit bare-mode warnings when importing helpers from app.py
logging.getLogger("streamlit").setLevel(logging.ERROR)

from scripts.rich_sentiment_helper import (
    RichDailySignals,
    RichSentimentCacheLoader,
    RichSignalPortfolioHedger,
)
from src.data.market_data import HistoricalMarketDataProvider
from src.data.product_models import BrcType, StructuredBrcTerms
from src.data.universe import UniverseCatalogService
from src.hedging.portfolio_hedger import (
    CALLED_REGIME_LABEL,
    HedgingBacktestSummary,
    SellSidePortfolioHedger,
)
from src.hedging.sentiment_engine import (
    DEFAULT_CLIFF_DAMPENING_BETA,
    DEFAULT_EMA_SMOOTHING_FACTOR,
    DEFAULT_PRE_HEDGE_ALPHA,
    NEUTRAL_SENTIMENT_SCORE,
    REGIME_KNOCKED_IN,
    REGIME_SUB_CONVERSION,
    REGIME_SUPER_DELTA_CLIFF,
    SentimentHedgingEngine,
)
from src.pricing.brc_generator import (
    BrcProductGenerator,
    CALENDAR_DAYS_PER_YEAR,
)
from src.services.thetadata_service import ThetaDataOptionService

# Output paths and plot appearance settings
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "thesis_results"
FIGURES_DIR = OUTPUT_ROOT / "figures"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURE_DPI = 300
FIGURE_THEME = "light"  # "light" (PDF/Word) or "dark" (app theme)

# Experiment and statistical analysis constants
VALUATION_END_DATE = date(2025, 12, 31)
PRICING_SIMULATION_COUNT = 25_000
DEFAULT_TC_BPS = 10.0
TC_SENSITIVITY_GRID_BPS: Tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 30.0)
PLACEBO_PERMUTATION_COUNT = 5
PLACEBO_RANDOM_SEED = 2025
TRADING_DAYS_PER_YEAR = 252
LEAD_LAG_OFFSETS: Tuple[int, ...] = (-5, -3, -1, 0, 1, 2, 3, 5, 10)
EVENT_WINDOW_HALF_WIDTH = 10
STRESS_DAILY_DROP_THRESHOLD = -0.03
ACTIVE_TILT_EPSILON = 1e-4
MIN_SIGNIFICANCE_SAMPLE_SIZE = 5
MIN_LEAD_LAG_OBSERVATIONS = 20
CVAR_TAIL_PERCENTILE = 5
MIN_BARRIER_RATIO = 0.50
MAX_BARRIER_RATIO = 0.80
DEFAULT_FALLBACK_RF_RATE = 0.045
DEFAULT_FALLBACK_VOL = 0.25
PERCENT_MULTIPLIER = 100.0
ZERO_FLOAT = 0.0

# Fallback profile parameters (overridden from app.py when available)
FALLBACK_CRN_SIM_COUNT = 4_000
FALLBACK_CONS_ALPHA = 0.20
FALLBACK_CONS_BETA = 0.48
FALLBACK_CONS_EMA = 0.25
FALLBACK_CONS_BAND = 0.04
FALLBACK_BAL_BAND = 0.05
FALLBACK_AGG_ALPHA = 0.58
FALLBACK_AGG_BETA = 0.88
FALLBACK_AGG_EMA = 0.55
FALLBACK_AGG_BAND = 0.06

# Strategy names (6 main strategies + 2 ablation arms used in TC sweep)
STRATEGY_UNHEDGED = "1. Fedezetlen (unhedged)"
STRATEGY_BS = "2. Klasszikus Black–Scholes delta"
STRATEGY_FINGPT_CONS = "3. FinGPT konzervatív (α=0,20, β=0,48)"
STRATEGY_FINGPT_BAL = "4. FinGPT kiegyensúlyozott (α=0,35, β=0,70)"
STRATEGY_FINGPT_RICH = "5. FinGPT gazdag kiegyensúlyozott (α=0,35, β=0,70)"
STRATEGY_FINGPT_AGG = "6. FinGPT agresszív (α=0,58, β=0,88)"
STRATEGY_STATIC_BAND = "Statikus WW sáv (szentiment nélkül)"
STRATEGY_PURE_FINGPT = "Tiszta FinGPT (sáv nélkül)"

ORDERED_STRATEGIES: Tuple[str, ...] = (
    STRATEGY_UNHEDGED,
    STRATEGY_BS,
    STRATEGY_FINGPT_CONS,
    STRATEGY_FINGPT_BAL,
    STRATEGY_FINGPT_RICH,
    STRATEGY_FINGPT_AGG,
)

SHORT_STRATEGY_LABELS: Dict[str, str] = {
    STRATEGY_UNHEDGED: "Fedezetlen",
    STRATEGY_BS: "Black–Scholes Δ",
    STRATEGY_FINGPT_CONS: "FinGPT konzervatív",
    STRATEGY_FINGPT_BAL: "FinGPT kiegyensúlyozott",
    STRATEGY_FINGPT_RICH: "FinGPT gazdag (kiegy.)",
    STRATEGY_FINGPT_AGG: "FinGPT agresszív",
}

PRODUCT_TYPE_LABELS: Dict[BrcType, str] = {
    BrcType.STANDARD: "Standard BRC",
    BrcType.AUTOCALLABLE: "Autocallable BRC",
    BrcType.CALLABLE: "Issuer Callable BRC",
}

REGIME_DISPLAY_MAP: Dict[str, str] = {
    REGIME_SUB_CONVERSION: "Normál (konverzió alatti)",
    REGIME_SUPER_DELTA_CLIFF: "Super-delta (cliff)",
    REGIME_KNOCKED_IN: "Knock-in (áttört)",
}

LIGHT_PALETTE: Dict[str, str] = {
    "bg": "#FFFFFF",
    "panel_bg": "#F8FAFC",
    "fg": "#0F172A",
    "muted": "#475569",
    "grid": "#CBD5E1",
    STRATEGY_UNHEDGED: "#94A3B8",
    STRATEGY_BS: "#0F172A",
    STRATEGY_FINGPT_CONS: "#0284C7",
    STRATEGY_FINGPT_BAL: "#059669",
    STRATEGY_FINGPT_RICH: "#D97706",
    STRATEGY_FINGPT_AGG: "#7C3AED",
    "accent_red": "#DC2626",
    "accent_amber": "#D97706",
    "band_only": "#64748B",
    "placebo": "#EA580C",
}

DARK_PALETTE: Dict[str, str] = {
    "bg": "#0E1117",
    "panel_bg": "#161B22",
    "fg": "#F1F5F9",
    "muted": "#94A3B8",
    "grid": "#334155",
    STRATEGY_UNHEDGED: "#94A3B8",
    STRATEGY_BS: "#FFFFFF",
    STRATEGY_FINGPT_CONS: "#38BDF8",
    STRATEGY_FINGPT_BAL: "#10B981",
    STRATEGY_FINGPT_RICH: "#F59E0B",
    STRATEGY_FINGPT_AGG: "#A855F7",
    "accent_red": "#EF4444",
    "accent_amber": "#FBBF24",
    "band_only": "#CBD5E1",
    "placebo": "#FB923C",
}

# Summary table image layout constants
TABLE_FIGSIZE: Tuple[float, float] = (11.8, 2.95)
TABLE_FONT_SIZE = 9.5
TABLE_HEADER_FONT_SIZE = 9.0
TABLE_ROW_SCALE_Y = 1.95
TABLE_HEADER_HEIGHT_MULT = 1.38
TABLE_CELL_PADDING = 0.06
TABLE_GRID_LINE_WIDTH = 0.6
TABLE_RULE_LINE_WIDTH = 1.2
TABLE_SUBTLE_BORDER = "#E5E7EB"

SUMMARY_TABLE_COLUMNS: Tuple[Tuple[str, str, float], ...] = (
    ("Stratégia", "Stratégia", 0.230),
    ("Átlag nettó PnL ($)", "Átlag nettó\nPnL ($)", 0.100),
    ("Medián nettó PnL ($)", "Medián nettó\nPnL ($)", 0.100),
    ("Átlag TC ($)", "Átlag TC\n($)", 0.085),
    ("Átlag PnL-vol ($)", "Átlag PnL-\nvol ($)", 0.095),
    ("Átlag Max DD ($)", "Átlag Max\nDD ($)", 0.095),
    ("95% CVaR ($)", "95% CVaR\n($)", 0.095),
    ("Átlag forgalom (db)", "Átlag forgalom\n(db)", 0.105),
    ("Nyerési arány BS ellen (%)", "Nyerés BS\nellen (%)", 0.095),
)

BASKET_SIZE_SPLIT_CSV = "basket_size_split.csv"
BASKET_BREAKDOWN_DECIMALS = 2
REQUIRED_BASKET_COLUMNS: Tuple[str, ...] = (
    "spec_id",
    "basket_size",
    "bs_net_pnl",
    "fingpt_bal_net_pnl",
    "fingpt_rich_net_pnl",
    "delta_net_pnl",
    "delta_gross_pnl",
    "tc_savings",
)


def format_hungarian_number(value: Any, decimals: int = 2) -> str:
    """
    Formats numbers with Hungarian decimal commas and typographic minus signs.

    Why: Keeps exported PNG tables consistent with Hungarian formatting.
    """
    if pd.isna(value):
        return "—"
    numeric = float(value)
    if not math.isfinite(numeric):
        return "—"
    return f"{numeric:.{decimals}f}".replace(".", ",").replace("-", "−")


@dataclass(frozen=True)
class ContractSpec:
    """
    Specification for one contract in the 60-contract experimental BRC portfolio.

    Why: Separates portfolio design (tickers, dates, barriers, tenors, regimes)
    from pricing and backtesting logic.
    """

    spec_id: str
    tickers: Tuple[str, ...]
    fixing_date: str
    barrier_ratio: float
    tenor_years: float
    product_type: BrcType
    sector_group: str
    vol_bucket: str
    market_regime: str


@dataclass(frozen=True)
class AppParityConfig:
    """
    Holds FinGPT parameters and helper functions imported directly from app.py.

    Why: Ensures the batch thesis script uses the exact same band widths, CRN
    simulation counts, and early-call logic as the interactive web app.
    """

    crn_sim_count: int
    cons_alpha: float
    cons_beta: float
    cons_ema: float
    cons_band: float
    bal_alpha: float
    bal_beta: float
    bal_ema: float
    bal_band: float
    agg_alpha: float
    agg_beta: float
    agg_ema: float
    agg_band: float
    greeks_calc_cls: Any
    resolve_early_call_fn: Any
    derive_sentiment_fn: Any
    unhedged_builder_fn: Any


@dataclass
class PreparedBacktestInputs:
    """
    Caches aligned market series, sentiment paths, and CRN Greeks for one BRC.

    Why: Computing Monte Carlo Greeks once per contract makes strategy loops,
    ablations, placebos, and TC sweeps much faster.
    """

    contract: StructuredBrcTerms
    dates_str: List[str]
    spot_matrix: List[List[float]]
    vol_matrix: List[List[float]]
    sent_matrix: List[List[float]]
    neutral_sent_matrix: List[List[float]]
    rf_rates: List[float]
    rem_tenors: List[float]
    init_spots: List[float]
    barriers: List[float]
    divs: List[float]
    corr_matrix: np.ndarray
    early_call_str: Optional[str]
    sentiment_sources: Dict[str, str]
    shared_calc: Any


def shift_date_to_weekday(date_str: str, offset_days: int) -> str:
    """Shifts an ISO date by offset_days, moving weekends forward to Monday."""
    shifted = date.fromisoformat(date_str) + timedelta(days=offset_days)
    if shifted.weekday() == 5:
        shifted += timedelta(days=2)
    elif shifted.weekday() == 6:
        shifted += timedelta(days=1)
    return shifted.isoformat()


def load_app_parity_config() -> AppParityConfig:
    """
    Loads shared FinGPT profile constants and helper functions from app.py.

    Why: Prevents parameter mismatches between app.py and the thesis experiment.
    """
    try:
        import app as app_mod
    except Exception as exc:
        raise RuntimeError(
            "Failed to import app.py. Run this script from the project root "
            "directory and ensure st.set_page_config is inside main()."
        ) from exc

    logging.getLogger(
        "streamlit.runtime.scriptrunner_utils.script_run_context"
    ).setLevel(logging.ERROR)
    logging.getLogger(
        "streamlit.runtime.state.session_state_proxy"
    ).setLevel(logging.ERROR)

    required_helpers = (
        "FastCachedGreeksCalculator",
        "resolve_contract_early_call_date",
        "derive_historical_sentiment_signal",
        "build_unhedged_baseline_summary",
    )
    missing = [name for name in required_helpers if not hasattr(app_mod, name)]
    if missing:
        raise AttributeError(
            f"Missing helper function(s) in app.py: {', '.join(missing)}"
        )

    cfg = AppParityConfig(
        crn_sim_count=int(
            getattr(
                app_mod, "HEDGING_CRN_SIMULATION_COUNT", FALLBACK_CRN_SIM_COUNT
            )
        ),
        cons_alpha=float(
            getattr(app_mod, "FINGPT_CONS_ALPHA", FALLBACK_CONS_ALPHA)
        ),
        cons_beta=float(
            getattr(app_mod, "FINGPT_CONS_BETA", FALLBACK_CONS_BETA)
        ),
        cons_ema=float(getattr(app_mod, "FINGPT_CONS_EMA", FALLBACK_CONS_EMA)),
        cons_band=float(
            getattr(app_mod, "FINGPT_CONS_BAND", FALLBACK_CONS_BAND)
        ),
        bal_alpha=DEFAULT_PRE_HEDGE_ALPHA,
        bal_beta=DEFAULT_CLIFF_DAMPENING_BETA,
        bal_ema=DEFAULT_EMA_SMOOTHING_FACTOR,
        bal_band=float(getattr(app_mod, "FINGPT_BAL_BAND", FALLBACK_BAL_BAND)),
        agg_alpha=float(
            getattr(app_mod, "FINGPT_AGG_ALPHA", FALLBACK_AGG_ALPHA)
        ),
        agg_beta=float(getattr(app_mod, "FINGPT_AGG_BETA", FALLBACK_AGG_BETA)),
        agg_ema=float(getattr(app_mod, "FINGPT_AGG_EMA", FALLBACK_AGG_EMA)),
        agg_band=float(getattr(app_mod, "FINGPT_AGG_BAND", FALLBACK_AGG_BAND)),
        greeks_calc_cls=app_mod.FastCachedGreeksCalculator,
        resolve_early_call_fn=app_mod.resolve_contract_early_call_date,
        derive_sentiment_fn=app_mod.derive_historical_sentiment_signal,
        unhedged_builder_fn=app_mod.build_unhedged_baseline_summary,
    )
    print(
        f"Szinkronizált sávparaméterek (app.py): "
        f"Cons={cfg.cons_band:.3f}, Bal={cfg.bal_band:.3f}, "
        f"Agg={cfg.agg_band:.3f} | CRN pályák={cfg.crn_sim_count}"
    )
    return cfg


def build_diversified_contract_specs() -> List[ContractSpec]:
    """
    Builds the 60-contract experimental BRC portfolio across all 30 US stocks.

    Why: Covers 2022 bear-market and 2023-2024 bull-market regimes, 1-3 stock
    baskets, 0.5y-2.0y tenors, and 50%-80% barriers across Standard,
    Autocallable, and Issuer Callable variants maturing by 2025-12-31.
    """
    templates: List[Tuple[Tuple[str, ...], str, float, float, str, str, str]] = [
        # 2022 Bear Market & Rate-Hike Shock (7 templates -> 21 contracts)
        (("AAPL",), "2022-02-15", 0.70, 1.00, "Technológia", "Közepes vol", "2022 Medvepiac"),
        (("NVDA",), "2022-03-15", 0.60, 1.50, "Technológia", "Magas vol", "2022 Medvepiac"),
        (("META", "NFLX"), "2022-02-15", 0.65, 1.00, "Kommunikáció", "Magas vol", "2022 Medvepiac"),
        (("AMZN", "TSLA"), "2022-04-18", 0.60, 1.50, "Ciklikus fogyasztás", "Magas vol", "2022 Medvepiac"),
        (("MSFT", "GOOGL", "CRM"), "2022-03-15", 0.65, 2.00, "Technológia", "Közepes vol", "2022 Medvepiac"),
        (("JPM", "BAC", "V"), "2022-06-15", 0.70, 1.00, "Pénzügy", "Alacsony vol", "2022 Medvepiac"),
        (("DIS", "HD", "WMT"), "2022-08-15", 0.70, 0.50, "Fogyasztás", "Közepes vol", "2022 Medvepiac"),
        # 2023 Recovery & Disinflation (6 templates -> 18 contracts)
        (("AAPL",), "2023-09-15", 0.70, 1.50, "Technológia", "Közepes vol", "2023–2024 Bikapiac"),
        (("TSLA",), "2023-11-15", 0.65, 1.00, "Ciklikus fogyasztás", "Magas vol", "2023–2024 Bikapiac"),
        (("MSFT", "GOOGL"), "2023-09-15", 0.70, 2.00, "Tech / Kommunikáció", "Közepes vol", "2023–2024 Bikapiac"),
        (("JPM", "MA"), "2023-06-15", 0.75, 1.50, "Pénzügy", "Alacsony vol", "2023–2024 Bikapiac"),
        (("LLY", "ABBV", "MRK"), "2023-02-15", 0.75, 2.00, "Egészségügy", "Alacsony vol", "2023–2024 Bikapiac"),
        (("XOM", "CVX", "PG"), "2023-09-15", 0.75, 1.50, "Energia / Alapfogyasztás", "Alacsony vol", "2023–2024 Bikapiac"),
        # 2024 High-Dispersion / AI Rotation (7 templates -> 21 contracts)
        (("NVDA",), "2024-02-15", 0.65, 1.00, "Technológia", "Magas vol", "2023–2024 Bikapiac"),
        (("UNH",), "2024-04-30", 0.75, 1.00, "Egészségügy", "Közepes vol", "2023–2024 Bikapiac"),
        (("AMD", "NVDA"), "2024-04-30", 0.60, 1.00, "Félvezetők", "Magas vol", "2023–2024 Bikapiac"),
        (("COST", "KO"), "2024-07-15", 0.80, 0.50, "Alapfogyasztás", "Alacsony vol", "2023–2024 Bikapiac"),
        (("AAPL", "MSFT", "AMZN"), "2024-04-30", 0.65, 1.00, "Mega-cap kosár", "Közepes vol", "2023–2024 Bikapiac"),
        (("NVDA", "AVGO", "AMD"), "2024-07-15", 0.55, 1.00, "Félvezetők", "Magas vol", "2023–2024 Bikapiac"),
        (("BRK-B", "JNJ", "PEP"), "2024-09-16", 0.75, 0.50, "Defenzív kosár", "Alacsony vol", "2023–2024 Bikapiac"),
    ]

    allowed_types: Tuple[BrcType, ...] = (
        BrcType.STANDARD,
        BrcType.AUTOCALLABLE,
        BrcType.CALLABLE,
    )
    # Offset dates and barriers per type so all 60 price paths remain distinct
    fixing_date_offsets: Dict[BrcType, int] = {
        BrcType.STANDARD: 0,
        BrcType.AUTOCALLABLE: 14,
        BrcType.CALLABLE: 28,
    }
    barrier_offsets: Dict[BrcType, float] = {
        BrcType.STANDARD: 0.00,
        BrcType.AUTOCALLABLE: -0.05,
        BrcType.CALLABLE: 0.03,
    }

    specs: List[ContractSpec] = []
    idx = 1
    for p_type in allowed_types:
        day_shift = fixing_date_offsets[p_type]
        bar_shift = barrier_offsets[p_type]
        for (
            tickers,
            fix_dt,
            base_bar,
            tenor_y,
            sector_grp,
            vol_bkt,
            mkt_reg,
        ) in templates:
            shifted_fix_dt = shift_date_to_weekday(fix_dt, day_shift)
            adj_bar = round(
                max(MIN_BARRIER_RATIO, min(MAX_BARRIER_RATIO, base_bar + bar_shift)),
                2,
            )
            specs.append(
                ContractSpec(
                    spec_id=f"BRC-{idx:02d}",
                    tickers=tickers,
                    fixing_date=shifted_fix_dt,
                    barrier_ratio=adj_bar,
                    tenor_years=tenor_y,
                    product_type=p_type,
                    sector_group=sector_grp,
                    vol_bucket=vol_bkt,
                    market_regime=mkt_reg,
                )
            )
            idx += 1

    return specs


def issue_calibrated_contract(
    spec: ContractSpec,
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
    generator: BrcProductGenerator,
) -> Tuple[StructuredBrcTerms, List[Any]]:
    """
    Prices and issues one BRC using skew-adjusted volatilities and Monte Carlo.

    Why: Mirrors Tab 1 of the Streamlit app so every test contract has a
    realistic fair coupon and barrier-adjusted volatility.
    """
    assets_data = [catalog.load_asset_dataset(t) for t in spec.tickers]
    fix_ts = pd.Timestamp(spec.fixing_date)
    explicit_vols: List[float] = []

    for asset in assets_data:
        df = asset.prices
        eligible = df.loc[df.index >= fix_ts]
        row = eligible.iloc[0] if not eligible.empty else df.iloc[-1]
        spot = float(row["Close"])
        rf_rate = float(row.get("risk_free_rate", DEFAULT_FALLBACK_RF_RATE))
        fallback_vol = float(
            row.get(
                "proxy_implied_volatility",
                row.get("rolling_volatility", DEFAULT_FALLBACK_VOL),
            )
        )
        snap = theta_service.get_or_compute_skew_snapshot(
            ticker=asset.ticker,
            trade_date_str=spec.fixing_date,
            spot_price=spot,
            fallback_atm_vol=fallback_vol,
            risk_free_rate=rf_rate,
            dividend_yield=asset.dividend_yield,
            barrier_ratio=spec.barrier_ratio,
            tenor_years=spec.tenor_years,
        )
        explicit_vols.append(float(snap.effective_pricing_vol))

    contract = generator.generate_worst_of_brc(
        assets_data=assets_data,
        issuance_date=spec.fixing_date,
        barrier_percent=spec.barrier_ratio,
        tenor_years=spec.tenor_years,
        coupon_frequency="quarterly",
        use_implied_volatility=True,
        explicit_volatilities=explicit_vols,
        product_type=spec.product_type,
    )
    return contract, assets_data


def prepare_contract_backtest_inputs(
    contract: StructuredBrcTerms,
    assets_data: Sequence[Any],
    cfg: AppParityConfig,
) -> PreparedBacktestInputs:
    """
    Aligns stock prices, daily sentiments, and a shared CRN Greek calculator.

    Why: Building these matrices once ensures all 6 strategies, ablations,
    placebos, and cost sweeps are compared on identical daily inputs.
    """
    early_call_str = cfg.resolve_early_call_fn(
        contract=contract,
        assets_data=assets_data,
    )

    start_ts = pd.Timestamp(contract.initial_fixing_date)
    end_ts = min(
        pd.Timestamp(contract.final_fixing_date),
        pd.Timestamp(VALUATION_END_DATE),
    )
    if end_ts < start_ts:
        end_ts = start_ts

    asset_map = {a.ticker: a for a in assets_data}
    common_idx: Optional[pd.DatetimeIndex] = None
    for u in contract.underlyings:
        df_u = asset_map[u.ticker].prices
        idx_slice = df_u.loc[
            (df_u.index >= start_ts) & (df_u.index <= end_ts)
        ].index
        common_idx = (
            idx_slice if common_idx is None else common_idx.intersection(idx_slice)
        )

    if common_idx is None or len(common_idx) == 0:
        first_df = asset_map[contract.underlyings[0].ticker].prices
        common_idx = first_df.loc[first_df.index <= start_ts].tail(2).index

    dates_str = [ts.strftime("%Y-%m-%d") for ts in common_idx]
    maturity_dt = contract.final_fixing_date
    rem_tenors = [
        max(
            1.0 / float(TRADING_DAYS_PER_YEAR),
            (maturity_dt - ts.date()).days / float(CALENDAR_DAYS_PER_YEAR),
        )
        for ts in common_idx
    ]

    first_df = asset_map[contract.underlyings[0].ticker].prices.loc[common_idx]
    rf_rates = (
        first_df["risk_free_rate"].astype(float).tolist()
        if "risk_free_rate" in first_df.columns
        else [contract.risk_free_rate] * len(common_idx)
    )

    fast_engine = BrcProductGenerator(
        nominal_value=contract.nominal_value,
        issuer_margin=contract.issuer_margin,
        simulation_count=cfg.crn_sim_count,
    )
    shared_calc = cfg.greeks_calc_cls(pricing_engine=fast_engine)

    num_assets = len(contract.underlyings)
    num_days = len(common_idx)
    per_asset_spots: List[List[float]] = []
    per_asset_vols: List[List[float]] = []
    per_asset_sents: List[List[float]] = []
    sentiment_sources: Dict[str, str] = {}

    for u in contract.underlyings:
        full_df_u = asset_map[u.ticker].prices
        df_u = full_df_u.loc[common_idx]
        per_asset_spots.append(df_u["Close"].astype(float).tolist())
        per_asset_vols.append([float(u.annualized_volatility)] * num_days)
        sent_vals, sent_src = cfg.derive_sentiment_fn(
            ticker=u.ticker,
            prices_df=full_df_u,
            date_index=common_idx,
            initial_spot=u.reference_level,
            barrier_level=u.barrier_level,
        )
        per_asset_sents.append(list(sent_vals))
        sentiment_sources[u.ticker] = str(sent_src)

    spot_matrix = [
        [per_asset_spots[a][t] for a in range(num_assets)]
        for t in range(num_days)
    ]
    vol_matrix = [
        [per_asset_vols[a][t] for a in range(num_assets)]
        for t in range(num_days)
    ]
    sent_matrix = [
        [per_asset_sents[a][t] for a in range(num_assets)]
        for t in range(num_days)
    ]
    neutral_sent_matrix = [
        [NEUTRAL_SENTIMENT_SCORE] * num_assets for _ in range(num_days)
    ]

    if num_assets == 1:
        corr_matrix = np.array([[1.0]], dtype=float)
    else:
        corr_matrix = shared_calc._engine._estimate_correlation_matrix(
            assets_data=assets_data,
            target_timestamp=start_ts,
        )

    return PreparedBacktestInputs(
        contract=contract,
        dates_str=dates_str,
        spot_matrix=spot_matrix,
        vol_matrix=vol_matrix,
        sent_matrix=sent_matrix,
        neutral_sent_matrix=neutral_sent_matrix,
        rf_rates=rf_rates,
        rem_tenors=rem_tenors,
        init_spots=[u.reference_level for u in contract.underlyings],
        barriers=[u.barrier_level for u in contract.underlyings],
        divs=[u.dividend_yield for u in contract.underlyings],
        corr_matrix=corr_matrix,
        early_call_str=early_call_str,
        sentiment_sources=sentiment_sources,
        shared_calc=shared_calc,
    )


def execute_single_strategy(
    prep: PreparedBacktestInputs,
    strategy_name: str,
    sentiment_engine: SentimentHedgingEngine,
    tc_bps: float,
    no_trade_band_ratio: float,
    use_sentiment_overlay: bool,
    custom_sent_matrix: Optional[List[List[float]]] = None,
) -> HedgingBacktestSummary:
    """Runs one SellSidePortfolioHedger configuration on cached CRN Greeks."""
    hedger = SellSidePortfolioHedger(
        greeks_calculator=prep.shared_calc,
        sentiment_engine=sentiment_engine,
        transaction_cost_bps=tc_bps,
        no_trade_band_ratio=no_trade_band_ratio,
    )
    return hedger.run_basket_backtest(
        strategy_name=strategy_name,
        dates=prep.dates_str,
        spot_matrix=prep.spot_matrix,
        risk_free_rates=prep.rf_rates,
        volatility_matrix=prep.vol_matrix,
        remaining_tenors=prep.rem_tenors,
        initial_spots=prep.init_spots,
        barrier_levels=prep.barriers,
        dividend_yields=prep.divs,
        correlation_matrix=prep.corr_matrix,
        coupon_rate=prep.contract.coupon_rate,
        nominal_value=prep.contract.nominal_value,
        daily_sentiment_matrix=(
            custom_sent_matrix
            if custom_sent_matrix is not None
            else prep.sent_matrix
        ),
        use_sentiment_overlay=use_sentiment_overlay,
        early_call_date=prep.early_call_str,
    )


def execute_rich_balanced_strategy(
    prep: PreparedBacktestInputs,
    rich_signals: RichDailySignals,
    strategy_name: str,
    sentiment_engine: SentimentHedgingEngine,
    tc_bps: float,
    no_trade_band_ratio: float,
) -> HedgingBacktestSummary:
    """
    Runs the rich-signal balanced FinGPT strategy on the shared CRN Greek cache.

    Why: Evaluates event weighting, news volume shocks, and headline disagreement
    using the exact same underlying Greeks as the baseline strategies.
    """
    hedger = RichSignalPortfolioHedger(
        greeks_calculator=prep.shared_calc,
        sentiment_engine=sentiment_engine,
        transaction_cost_bps=tc_bps,
        no_trade_band_ratio=no_trade_band_ratio,
    )
    return hedger.run_rich_basket_backtest(
        strategy_name=strategy_name,
        dates=prep.dates_str,
        spot_matrix=prep.spot_matrix,
        risk_free_rates=prep.rf_rates,
        volatility_matrix=prep.vol_matrix,
        remaining_tenors=prep.rem_tenors,
        initial_spots=prep.init_spots,
        barrier_levels=prep.barriers,
        dividend_yields=prep.divs,
        correlation_matrix=prep.corr_matrix,
        coupon_rate=prep.contract.coupon_rate,
        nominal_value=prep.contract.nominal_value,
        rich_signals=rich_signals,
        early_call_date=prep.early_call_str,
    )


def convert_summary_to_daily_df(
    summary: HedgingBacktestSummary,
    spec_id: str,
    strategy_name: str,
) -> pd.DataFrame:
    """Converts a HedgingBacktestSummary's daily records into a DataFrame."""
    rows: List[Dict[str, Any]] = []
    for rec in summary.daily_records:
        rows.append(
            {
                "spec_id": spec_id,
                "strategy": strategy_name,
                "date": pd.Timestamp(rec.date),
                "spot_price": float(rec.spot_price),
                "moneyness_pct": float(rec.moneyness_pct),
                "raw_sentiment": float(rec.raw_sentiment),
                "smoothed_sentiment": float(rec.smoothed_sentiment),
                "active_regime": str(rec.active_regime),
                "target_shares": float(rec.target_shares),
                "traded_shares": float(rec.traded_shares),
                "step_tc": float(rec.transaction_cost_usd),
                "cum_net_pnl": float(rec.net_hedging_pnl_usd),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.sort_values("date").reset_index(drop=True)
    df["daily_net_pnl"] = df["cum_net_pnl"].diff().fillna(
        df["cum_net_pnl"].iloc[0]
    )
    df["daily_gross_pnl"] = df["daily_net_pnl"] + df["step_tc"]
    df["cum_tc"] = df["step_tc"].cumsum()
    df["underlying_ret"] = df["moneyness_pct"].pct_change().fillna(ZERO_FLOAT)
    df["spot_diff"] = df["spot_price"].diff().fillna(ZERO_FLOAT)
    return df


def classify_sentiment_coverage(sentiment_sources: Dict[str, str]) -> str:
    """Labels whether a contract used cached FinGPT scores, proxy, or both."""
    is_real = [
        ("fingpt" in src.lower()) and ("proxy" not in src.lower())
        for src in sentiment_sources.values()
    ]
    if all(is_real):
        return "Valós FinGPT"
    if any(is_real):
        return "Vegyes (FinGPT + proxy)"
    return "Kauzális proxy"


def classify_lifecycle_outcome(
    summary: HedgingBacktestSummary,
    early_call_str: Optional[str],
) -> str:
    """Groups contracts by realized lifecycle path for breakdown charts."""
    regimes = [r.active_regime for r in summary.daily_records]
    if summary.barrier_breached or REGIME_KNOCKED_IN in regimes:
        return "Knock-in áttörés"
    if REGIME_SUPER_DELTA_CLIFF in regimes:
        return "Super-delta stressz"
    if early_call_str is not None and CALLED_REGIME_LABEL in regimes:
        return "Korán visszahívva"
    return "Nyugodt lejárat"


def run_paired_significance_tests(
    diff_values: np.ndarray,
) -> Tuple[float, float]:
    """Computes paired t-test and Wilcoxon signed-rank p-values vs. BS."""
    clean = diff_values[np.isfinite(diff_values)]
    if (
        not SCIPY_AVAILABLE
        or len(clean) < MIN_SIGNIFICANCE_SAMPLE_SIZE
        or np.allclose(clean, ZERO_FLOAT)
    ):
        return float("nan"), float("nan")

    _, t_pval = scipy_stats.ttest_1samp(clean, popmean=ZERO_FLOAT)
    try:
        _, w_pval = scipy_stats.wilcoxon(clean, zero_method="wilcox")
    except ValueError:
        w_pval = float("nan")
    return float(t_pval), float(w_pval)


class PortfolioExperimentRunner:
    """
    Runs the 60-contract backtest study, ablations, placebo tests, and TC sweeps.

    Why: Reuses each contract's CRN Greek cache across all strategies and
    diagnostic runs so results are fast and directly comparable.
    """

    def __init__(
        self,
        catalog: UniverseCatalogService,
        theta_service: ThetaDataOptionService,
        cfg: AppParityConfig,
    ) -> None:
        self._catalog = catalog
        self._theta_service = theta_service
        self._cfg = cfg
        self._generator = BrcProductGenerator(
            simulation_count=PRICING_SIMULATION_COUNT
        )
        self._rng = np.random.default_rng(PLACEBO_RANDOM_SEED)
        self._rich_loader = RichSentimentCacheLoader()

    def _build_profile_engines(
        self,
    ) -> List[Tuple[str, SentimentHedgingEngine, float]]:
        """Creates the three FinGPT profiles using parameters synced with app.py."""
        return [
            (
                STRATEGY_FINGPT_CONS,
                SentimentHedgingEngine(
                    pre_hedge_alpha=self._cfg.cons_alpha,
                    cliff_dampening_beta=self._cfg.cons_beta,
                    ema_smoothing_factor=self._cfg.cons_ema,
                ),
                self._cfg.cons_band,
            ),
            (
                STRATEGY_FINGPT_BAL,
                SentimentHedgingEngine(
                    pre_hedge_alpha=self._cfg.bal_alpha,
                    cliff_dampening_beta=self._cfg.bal_beta,
                    ema_smoothing_factor=self._cfg.bal_ema,
                ),
                self._cfg.bal_band,
            ),
            (
                STRATEGY_FINGPT_AGG,
                SentimentHedgingEngine(
                    pre_hedge_alpha=self._cfg.agg_alpha,
                    cliff_dampening_beta=self._cfg.agg_beta,
                    ema_smoothing_factor=self._cfg.agg_ema,
                ),
                self._cfg.agg_band,
            ),
        ]

    def _run_ablation_and_placebo(
        self,
        prep: PreparedBacktestInputs,
        spec: ContractSpec,
        bs_sum: HedgingBacktestSummary,
        bal_sum: HedgingBacktestSummary,
        bal_engine: SentimentHedgingEngine,
    ) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """
        Separates Balanced FinGPT gains into static band, pure overlay, synergy,
        and timing effects vs. shuffled-sentiment placebos.
        """
        zero_sent_engine = SentimentHedgingEngine(
            pre_hedge_alpha=ZERO_FLOAT,
            cliff_dampening_beta=ZERO_FLOAT,
            ema_smoothing_factor=self._cfg.bal_ema,
        )

        # Arm 1: Static Whalley-Wilmott no-trade band with neutral sentiment
        static_band_sum = execute_single_strategy(
            prep=prep,
            strategy_name="ABL_STATIC_BAND",
            sentiment_engine=zero_sent_engine,
            tc_bps=DEFAULT_TC_BPS,
            no_trade_band_ratio=self._cfg.bal_band,
            use_sentiment_overlay=True,
            custom_sent_matrix=prep.neutral_sent_matrix,
        )

        # Arm 2: FinGPT delta overlay without any no-trade band
        pure_overlay_sum = execute_single_strategy(
            prep=prep,
            strategy_name="ABL_PURE_FINGPT_NO_BAND",
            sentiment_engine=bal_engine,
            tc_bps=DEFAULT_TC_BPS,
            no_trade_band_ratio=ZERO_FLOAT,
            use_sentiment_overlay=True,
        )

        # Arm 3: Shuffled-sentiment placebo (same distribution, broken date order)
        placebo_pnls: List[float] = []
        sent_arr = np.asarray(prep.sent_matrix, dtype=float)
        for _ in range(PLACEBO_PERMUTATION_COUNT):
            perm_idx = self._rng.permutation(len(sent_arr))
            shuffled_mat = sent_arr[perm_idx].tolist()
            p_sum = execute_single_strategy(
                prep=prep,
                strategy_name="ABL_PLACEBO",
                sentiment_engine=bal_engine,
                tc_bps=DEFAULT_TC_BPS,
                no_trade_band_ratio=self._cfg.bal_band,
                use_sentiment_overlay=True,
                custom_sent_matrix=shuffled_mat,
            )
            placebo_pnls.append(p_sum.terminal_hedging_pnl_usd)

        bs_net = bs_sum.terminal_hedging_pnl_usd
        bal_net = bal_sum.terminal_hedging_pnl_usd
        band_net = static_band_sum.terminal_hedging_pnl_usd
        overlay_net = pure_overlay_sum.terminal_hedging_pnl_usd
        placebo_net = float(np.mean(placebo_pnls))

        effect_static_band = band_net - bs_net
        effect_pure_fingpt = overlay_net - bs_net
        total_delta = bal_net - bs_net
        effect_adaptive_synergy = (
            total_delta - effect_static_band - effect_pure_fingpt
        )
        effect_timing_vs_placebo = bal_net - placebo_net

        static_band_tc_savings = (
            bs_sum.total_transaction_costs_usd
            - static_band_sum.total_transaction_costs_usd
        )
        pure_fingpt_gross_alpha = (
            overlay_net + pure_overlay_sum.total_transaction_costs_usd
        ) - (bs_net + bs_sum.total_transaction_costs_usd)

        ablation_row = {
            "spec_id": spec.spec_id,
            "market_regime": spec.market_regime,
            "bs_net_pnl": bs_net,
            "static_band_net_pnl": band_net,
            "pure_fingpt_no_band_pnl": overlay_net,
            "placebo_shuffled_pnl": placebo_net,
            "full_fingpt_bal_pnl": bal_net,
            "static_band_tc_savings": static_band_tc_savings,
            "pure_fingpt_gross_alpha": pure_fingpt_gross_alpha,
            "effect_static_band": effect_static_band,
            "effect_pure_fingpt_overlay": effect_pure_fingpt,
            "effect_adaptive_synergy": effect_adaptive_synergy,
            "effect_timing_vs_placebo": effect_timing_vs_placebo,
            "total_delta_pnl": total_delta,
        }

        pure_overlay_daily = convert_summary_to_daily_df(
            pure_overlay_sum, spec.spec_id, "PURE_FINGPT_NO_BAND"
        )
        return ablation_row, pure_overlay_daily

    def _run_tc_sweep(
        self,
        prep: PreparedBacktestInputs,
        spec: ContractSpec,
        profiles: List[Tuple[str, SentimentHedgingEngine, float]],
        rich_signals: RichDailySignals,
    ) -> List[Dict[str, Any]]:
        """Tests key strategies across transaction costs from 0 to 30 bps."""
        bal_engine = profiles[1][1]
        zero_sent_engine = SentimentHedgingEngine(
            pre_hedge_alpha=ZERO_FLOAT,
            cliff_dampening_beta=ZERO_FLOAT,
            ema_smoothing_factor=self._cfg.bal_ema,
        )
        rows: List[Dict[str, Any]] = []

        for bps in TC_SENSITIVITY_GRID_BPS:
            runs = [
                (STRATEGY_BS, bal_engine, ZERO_FLOAT, False, prep.sent_matrix),
                (
                    STRATEGY_STATIC_BAND,
                    zero_sent_engine,
                    self._cfg.bal_band,
                    True,
                    prep.neutral_sent_matrix,
                ),
                (
                    STRATEGY_PURE_FINGPT,
                    bal_engine,
                    ZERO_FLOAT,
                    True,
                    prep.sent_matrix,
                ),
                (
                    STRATEGY_FINGPT_BAL,
                    bal_engine,
                    self._cfg.bal_band,
                    True,
                    prep.sent_matrix,
                ),
            ]
            for label, eng, band_r, use_ov, s_mat in runs:
                res = execute_single_strategy(
                    prep=prep,
                    strategy_name=label,
                    sentiment_engine=eng,
                    tc_bps=bps,
                    no_trade_band_ratio=band_r,
                    use_sentiment_overlay=use_ov,
                    custom_sent_matrix=s_mat,
                )
                rows.append(
                    {
                        "spec_id": spec.spec_id,
                        "tc_bps": float(bps),
                        "strategy": label,
                        "final_net_pnl": res.terminal_hedging_pnl_usd,
                        "final_tc": res.total_transaction_costs_usd,
                        "final_gross_pnl": (
                            res.terminal_hedging_pnl_usd
                            + res.total_transaction_costs_usd
                        ),
                    }
                )

            rich_tc_res = execute_rich_balanced_strategy(
                prep=prep,
                rich_signals=rich_signals,
                strategy_name=STRATEGY_FINGPT_RICH,
                sentiment_engine=bal_engine,
                tc_bps=bps,
                no_trade_band_ratio=self._cfg.bal_band,
            )
            rows.append(
                {
                    "spec_id": spec.spec_id,
                    "tc_bps": float(bps),
                    "strategy": STRATEGY_FINGPT_RICH,
                    "final_net_pnl": rich_tc_res.terminal_hedging_pnl_usd,
                    "final_tc": rich_tc_res.total_transaction_costs_usd,
                    "final_gross_pnl": (
                        rich_tc_res.terminal_hedging_pnl_usd
                        + rich_tc_res.total_transaction_costs_usd
                    ),
                }
            )
        return rows

    def run_all(self, specs: Sequence[ContractSpec]) -> Dict[str, pd.DataFrame]:
        """Executes the full experiment across all contract specifications."""
        profiles = self._build_profile_engines()
        bal_engine = profiles[1][1]

        contract_rows: List[Dict[str, Any]] = []
        strategy_rows: List[Dict[str, Any]] = []
        ablation_rows: List[Dict[str, Any]] = []
        tc_rows: List[Dict[str, Any]] = []
        daily_frames: List[pd.DataFrame] = []
        pure_overlay_frames: List[pd.DataFrame] = []

        for idx, spec in enumerate(specs, start=1):
            barrier_pct = int(round(spec.barrier_ratio * PERCENT_MULTIPLIER))
            print(
                f"[{idx:02d}/{len(specs)}] {spec.spec_id} | "
                f"{spec.market_regime} | "
                f"{PRODUCT_TYPE_LABELS[spec.product_type]} | "
                f"{'+'.join(spec.tickers)} | {spec.fixing_date} | "
                f"korlát={barrier_pct}%"
            )

            try:
                contract, assets_data = issue_calibrated_contract(
                    spec=spec,
                    catalog=self._catalog,
                    theta_service=self._theta_service,
                    generator=self._generator,
                )
                prep = prepare_contract_backtest_inputs(
                    contract=contract,
                    assets_data=assets_data,
                    cfg=self._cfg,
                )
            except Exception as exc:
                print(f"  -> Kihagyva (árazási/adat hiba): {exc}")
                continue

            # 1. Core 6 strategies at baseline transaction cost (10 bps)
            bs_sum = execute_single_strategy(
                prep=prep,
                strategy_name=STRATEGY_BS,
                sentiment_engine=bal_engine,
                tc_bps=DEFAULT_TC_BPS,
                no_trade_band_ratio=ZERO_FLOAT,
                use_sentiment_overlay=False,
            )
            summaries: Dict[str, HedgingBacktestSummary] = {
                STRATEGY_UNHEDGED: self._cfg.unhedged_builder_fn(bs_sum),
                STRATEGY_BS: bs_sum,
            }
            for label, eng, band_r in profiles:
                summaries[label] = execute_single_strategy(
                    prep=prep,
                    strategy_name=label,
                    sentiment_engine=eng,
                    tc_bps=DEFAULT_TC_BPS,
                    no_trade_band_ratio=band_r,
                    use_sentiment_overlay=True,
                )

            rich_signals = self._rich_loader.build_basket_rich_signals(
                dates_str=prep.dates_str,
                tickers=[u.ticker for u in prep.contract.underlyings],
                fallback_sent_matrix=prep.sent_matrix,
            )
            summaries[STRATEGY_FINGPT_RICH] = execute_rich_balanced_strategy(
                prep=prep,
                rich_signals=rich_signals,
                strategy_name=STRATEGY_FINGPT_RICH,
                sentiment_engine=bal_engine,
                tc_bps=DEFAULT_TC_BPS,
                no_trade_band_ratio=self._cfg.bal_band,
            )

            cov_label = classify_sentiment_coverage(prep.sentiment_sources)
            bal_sum = summaries[STRATEGY_FINGPT_BAL]
            rich_sum = summaries[STRATEGY_FINGPT_RICH]
            outcome_label = classify_lifecycle_outcome(
                bal_sum, prep.early_call_str
            )

            # 2. Record daily trajectories and per-strategy summary rows
            for strat_name in ORDERED_STRATEGIES:
                s_obj = summaries[strat_name]
                df_d = convert_summary_to_daily_df(
                    s_obj, spec.spec_id, strat_name
                )
                daily_frames.append(df_d)

                active_days = df_d.loc[
                    df_d["active_regime"] != CALLED_REGIME_LABEL
                ]
                gross_pnl = (
                    s_obj.terminal_hedging_pnl_usd
                    + s_obj.total_transaction_costs_usd
                )
                strategy_rows.append(
                    {
                        "spec_id": spec.spec_id,
                        "isin": contract.isin,
                        "market_regime": spec.market_regime,
                        "product_type": PRODUCT_TYPE_LABELS[spec.product_type],
                        "basket_size": len(spec.tickers),
                        "sector_group": spec.sector_group,
                        "vol_bucket": spec.vol_bucket,
                        "sentiment_coverage": cov_label,
                        "outcome": outcome_label,
                        "strategy": strat_name,
                        "final_net_pnl": s_obj.terminal_hedging_pnl_usd,
                        "final_tc": s_obj.total_transaction_costs_usd,
                        "final_gross_pnl": gross_pnl,
                        "ann_pnl_vol": s_obj.pnl_volatility_usd,
                        "max_drawdown": s_obj.max_drawdown_usd,
                        "turnover_shares": s_obj.total_shares_traded,
                        "active_days": len(active_days),
                        "super_delta_days": int(
                            (
                                active_days["active_regime"]
                                == REGIME_SUPER_DELTA_CLIFF
                            ).sum()
                        ),
                        "knock_in_days": int(
                            (
                                active_days["active_regime"]
                                == REGIME_KNOCKED_IN
                            ).sum()
                        ),
                    }
                )

            # 3. Record contract-level overview (Balanced & Rich FinGPT vs. BS)
            bal_active = [
                r
                for r in bal_sum.daily_records
                if r.active_regime != CALLED_REGIME_LABEL
            ]
            bal_gross = (
                bal_sum.terminal_hedging_pnl_usd
                + bal_sum.total_transaction_costs_usd
            )
            bs_gross = (
                bs_sum.terminal_hedging_pnl_usd
                + bs_sum.total_transaction_costs_usd
            )

            contract_rows.append(
                {
                    "spec_id": spec.spec_id,
                    "isin": contract.isin,
                    "tickers": ", ".join(spec.tickers),
                    "market_regime": spec.market_regime,
                    "product_type": PRODUCT_TYPE_LABELS[spec.product_type],
                    "basket_size": len(spec.tickers),
                    "sector_group": spec.sector_group,
                    "vol_bucket": spec.vol_bucket,
                    "fixing_date": spec.fixing_date,
                    "barrier_pct": barrier_pct,
                    "tenor_years": spec.tenor_years,
                    "coupon_pct": round(
                        contract.coupon_rate * PERCENT_MULTIPLIER, 2
                    ),
                    "sentiment_coverage": cov_label,
                    "outcome": outcome_label,
                    "active_days": len(bal_active),
                    "super_delta_days": sum(
                        1
                        for r in bal_active
                        if r.active_regime == REGIME_SUPER_DELTA_CLIFF
                    ),
                    "knock_in_days": sum(
                        1
                        for r in bal_active
                        if r.active_regime == REGIME_KNOCKED_IN
                    ),
                    "bs_net_pnl": bs_sum.terminal_hedging_pnl_usd,
                    "fingpt_bal_net_pnl": bal_sum.terminal_hedging_pnl_usd,
                    "delta_net_pnl": (
                        bal_sum.terminal_hedging_pnl_usd
                        - bs_sum.terminal_hedging_pnl_usd
                    ),
                    "delta_gross_pnl": bal_gross - bs_gross,
                    "tc_savings": (
                        bs_sum.total_transaction_costs_usd
                        - bal_sum.total_transaction_costs_usd
                    ),
                    "fingpt_rich_net_pnl": rich_sum.terminal_hedging_pnl_usd,
                    "delta_rich_net_pnl": (
                        rich_sum.terminal_hedging_pnl_usd
                        - bs_sum.terminal_hedging_pnl_usd
                    ),
                }
            )

            # 4. Ablation & shuffled-sentiment placebo tests
            ab_row, pure_ov_daily = self._run_ablation_and_placebo(
                prep=prep,
                spec=spec,
                bs_sum=bs_sum,
                bal_sum=bal_sum,
                bal_engine=bal_engine,
            )
            ablation_rows.append(ab_row)
            pure_overlay_frames.append(pure_ov_daily)

            # 5. Transaction cost sensitivity sweep (0-30 bps)
            tc_rows.extend(
                self._run_tc_sweep(
                    prep=prep,
                    spec=spec,
                    profiles=profiles,
                    rich_signals=rich_signals,
                )
            )

        return {
            "contracts": pd.DataFrame(contract_rows),
            "strategies": pd.DataFrame(strategy_rows),
            "ablations": pd.DataFrame(ablation_rows),
            "tc_sensitivity": pd.DataFrame(tc_rows),
            "daily": (
                pd.concat(daily_frames, ignore_index=True)
                if daily_frames
                else pd.DataFrame()
            ),
            "pure_overlay_daily": (
                pd.concat(pure_overlay_frames, ignore_index=True)
                if pure_overlay_frames
                else pd.DataFrame()
            ),
        }


class AttributionAnalyzer:
    """
    Computes summary tables, regime attribution, and lead-lag timing diagnostics.

    Why: Keeps statistical calculations separate from simulation and plotting.
    """

    @staticmethod
    def build_strategy_summary_table(
        strategies_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Aggregates portfolio metrics per strategy with significance tests vs. BS."""
        bs_pnl = (
            strategies_df.loc[strategies_df["strategy"] == STRATEGY_BS]
            .set_index("spec_id")["final_net_pnl"]
        )
        bs_vol = (
            strategies_df.loc[strategies_df["strategy"] == STRATEGY_BS]
            .set_index("spec_id")["ann_pnl_vol"]
        )

        rows: List[Dict[str, Any]] = []
        for strat in ORDERED_STRATEGIES:
            sub = strategies_df.loc[strategies_df["strategy"] == strat].copy()
            if sub.empty:
                continue

            sub["diff_vs_bs"] = sub["final_net_pnl"] - sub["spec_id"].map(
                bs_pnl
            )
            sub["vol_diff_vs_bs"] = sub["ann_pnl_vol"] - sub["spec_id"].map(
                bs_vol
            )
            pnl_arr = sub["final_net_pnl"].to_numpy(dtype=float)
            q05 = float(np.percentile(pnl_arr, CVAR_TAIL_PERCENTILE))
            cvar_95 = float(pnl_arr[pnl_arr <= q05].mean())
            t_pval, w_pval = run_paired_significance_tests(
                sub["diff_vs_bs"].to_numpy(dtype=float)
            )

            rows.append(
                {
                    "Stratégia": SHORT_STRATEGY_LABELS[strat],
                    "Szerződések (db)": len(sub),
                    "Összes nettó PnL ($)": sub["final_net_pnl"].sum(),
                    "Átlag nettó PnL ($)": sub["final_net_pnl"].mean(),
                    "Medián nettó PnL ($)": sub["final_net_pnl"].median(),
                    "Átlag bruttó PnL ($)": sub["final_gross_pnl"].mean(),
                    "Átlag TC ($)": sub["final_tc"].mean(),
                    "Átlag PnL-vol ($)": sub["ann_pnl_vol"].mean(),
                    "Átlag Max DD ($)": sub["max_drawdown"].mean(),
                    "95% CVaR ($)": cvar_95,
                    "Átlag forgalom (db)": sub["turnover_shares"].mean(),
                    "Nyerési arány BS ellen (%)": float(
                        (sub["diff_vs_bs"] > ZERO_FLOAT).mean()
                        * PERCENT_MULTIPLIER
                    ),
                    "Vol-csökkentés aránya (%)": float(
                        (sub["vol_diff_vs_bs"] < ZERO_FLOAT).mean()
                        * PERCENT_MULTIPLIER
                    ),
                    "Paired t-test p": t_pval,
                    "Wilcoxon p": w_pval,
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def build_regime_attribution(daily_df: pd.DataFrame) -> pd.DataFrame:
        """Breaks down Balanced FinGPT vs. BS daily PnL across active hedge regimes."""
        bs_df = daily_df.loc[daily_df["strategy"] == STRATEGY_BS]
        fg_df = daily_df.loc[daily_df["strategy"] == STRATEGY_FINGPT_BAL]

        merged = fg_df.merge(
            bs_df[
                [
                    "spec_id",
                    "date",
                    "daily_net_pnl",
                    "daily_gross_pnl",
                    "step_tc",
                    "target_shares",
                ]
            ],
            on=["spec_id", "date"],
            suffixes=("_fg", "_bs"),
        )
        merged = merged.loc[
            merged["active_regime"] != CALLED_REGIME_LABEL
        ].copy()
        if merged.empty:
            return pd.DataFrame()

        merged["regime_label"] = merged["active_regime"].map(
            lambda x: REGIME_DISPLAY_MAP.get(x, x)
        )
        merged["delta_net_pnl"] = (
            merged["daily_net_pnl_fg"] - merged["daily_net_pnl_bs"]
        )
        merged["delta_gross_pnl"] = (
            merged["daily_gross_pnl_fg"] - merged["daily_gross_pnl_bs"]
        )
        merged["tc_savings"] = merged["step_tc_bs"] - merged["step_tc_fg"]

        return (
            merged.groupby("regime_label", as_index=False)
            .agg(
                napok=("date", "count"),
                osszes_delta_net_pnl=("delta_net_pnl", "sum"),
                osszes_delta_gross_pnl=("delta_gross_pnl", "sum"),
                osszes_tc_megtakaritas=("tc_savings", "sum"),
            )
            .sort_values("napok", ascending=False)
        )

    @staticmethod
    def _format_signed_hu(value: float) -> str:
        """Formats a signed dollar amount using Hungarian decimal commas."""
        formatted = f"{float(value):+.{BASKET_BREAKDOWN_DECIMALS}f}"
        return formatted.replace(".", ",")

    @classmethod
    def build_basket_size_breakdown(
        cls,
        contracts_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Summarizes hedging performance by basket size (1, 2, or 3 stocks).

        Why: Packs contract counts and gross/TC attribution into 6 compact
        columns so the table fits cleanly on a thesis page.
        """
        if contracts_df.empty:
            return pd.DataFrame()

        missing_cols = [
            col
            for col in REQUIRED_BASKET_COLUMNS
            if col not in contracts_df.columns
        ]
        if missing_cols:
            raise ValueError(
                "Missing column(s) for basket breakdown: "
                f"{', '.join(missing_cols)}"
            )

        grouped = (
            contracts_df.groupby("basket_size", as_index=False)
            .agg(
                contract_count=("spec_id", "count"),
                bs_mean=("bs_net_pnl", "mean"),
                bal_mean=("fingpt_bal_net_pnl", "mean"),
                rich_mean=("fingpt_rich_net_pnl", "mean"),
                delta_bal_mean=("delta_net_pnl", "mean"),
                gross_mean=("delta_gross_pnl", "mean"),
                tc_mean=("tc_savings", "mean"),
            )
            .sort_values("basket_size")
            .reset_index(drop=True)
        )

        rows: List[Dict[str, Any]] = []
        for _, row in grouped.iterrows():
            size_int = int(row["basket_size"])
            count_int = int(row["contract_count"])
            gross_tc_str = (
                f"{cls._format_signed_hu(row['gross_mean'])} / "
                f"{cls._format_signed_hu(row['tc_mean'])}"
            )
            rows.append(
                {
                    "Kosárméret": f"{size_int} részvény (n = {count_int})",
                    "BS átlag ($)": round(
                        float(row["bs_mean"]), BASKET_BREAKDOWN_DECIMALS
                    ),
                    "FinGPT kiegy. ($)": round(
                        float(row["bal_mean"]), BASKET_BREAKDOWN_DECIMALS
                    ),
                    "FinGPT gazdag ($)": round(
                        float(row["rich_mean"]), BASKET_BREAKDOWN_DECIMALS
                    ),
                    "Δ Kiegy. vs. BS ($)": round(
                        float(row["delta_bal_mean"]), BASKET_BREAKDOWN_DECIMALS
                    ),
                    "Bruttó / TC ($)": gross_tc_str,
                }
            )

        return pd.DataFrame(rows)

    @staticmethod
    def analyze_lead_lag_and_events(
        daily_df: pd.DataFrame,
        pure_overlay_daily: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
        """
        Checks whether FinGPT sentiment leads stock returns and stress drops.

        Why: Measures lead-lag correlations, pure no-band tilt hit rate, and
        average sentiment around single-day drops of 3% or more.
        """
        bs_df = daily_df.loc[daily_df["strategy"] == STRATEGY_BS]
        fg_df = daily_df.loc[daily_df["strategy"] == STRATEGY_FINGPT_BAL]

        merged = fg_df.merge(
            bs_df[["spec_id", "date", "target_shares"]],
            on=["spec_id", "date"],
            suffixes=("_fg", "_bs"),
        )
        merged = merged.loc[
            merged["active_regime"] != CALLED_REGIME_LABEL
        ].copy()
        if merged.empty:
            return pd.DataFrame(), pd.DataFrame(), {}

        merged = merged.sort_values(["spec_id", "date"]).reset_index(drop=True)
        merged["active_tilt_shares"] = (
            merged["target_shares_fg"] - merged["target_shares_bs"]
        )

        # 1. Lead-lag correlations (k > 0: sentiment on day t vs. return on t+k)
        lead_lag_rows: List[Dict[str, float]] = []
        for offset in LEAD_LAG_OFFSETS:
            shifted_ret = merged.groupby("spec_id")["underlying_ret"].shift(
                -offset
            )
            valid_raw = merged["raw_sentiment"].notna() & shifted_ret.notna()
            valid_ema = (
                merged["smoothed_sentiment"].notna() & shifted_ret.notna()
            )
            raw_corr = (
                float(
                    merged.loc[valid_raw, "raw_sentiment"].corr(
                        shifted_ret[valid_raw]
                    )
                )
                if valid_raw.sum() > MIN_LEAD_LAG_OBSERVATIONS
                else ZERO_FLOAT
            )
            ema_corr = (
                float(
                    merged.loc[valid_ema, "smoothed_sentiment"].corr(
                        shifted_ret[valid_ema]
                    )
                )
                if valid_ema.sum() > MIN_LEAD_LAG_OBSERVATIONS
                else ZERO_FLOAT
            )
            lead_lag_rows.append(
                {
                    "lag_days": offset,
                    "raw_sentiment_corr": raw_corr,
                    "ema_sentiment_corr": ema_corr,
                }
            )

        # 2. Directional hit rate for pure (no-band) sentiment share tilts
        timing_stats: Dict[str, float] = {}
        if not pure_overlay_daily.empty:
            ov_m = pure_overlay_daily.merge(
                bs_df[["spec_id", "date", "target_shares"]],
                on=["spec_id", "date"],
                suffixes=("_ov", "_bs"),
            )
            ov_m = ov_m.loc[
                ov_m["active_regime"] != CALLED_REGIME_LABEL
            ].sort_values(["spec_id", "date"])
            ov_m["pure_tilt"] = (
                ov_m["target_shares_ov"] - ov_m["target_shares_bs"]
            )
            next_diff = ov_m.groupby("spec_id")["spot_diff"].shift(-1)
            act = (
                ov_m["pure_tilt"].abs() > ACTIVE_TILT_EPSILON
            ) & next_diff.notna()
            tilt_pnl = ov_m.loc[act, "pure_tilt"] * next_diff[act]
            timing_stats["pure_tilt_active_days"] = float(act.sum())
            timing_stats["pure_tilt_hit_rate_pct"] = (
                float((tilt_pnl > ZERO_FLOAT).mean() * PERCENT_MULTIPLIER)
                if len(tilt_pnl) > 0
                else ZERO_FLOAT
            )
            timing_stats["pure_tilt_total_timing_pnl"] = (
                float(tilt_pnl.sum()) if len(tilt_pnl) > 0 else ZERO_FLOAT
            )

        # 3. Event study window [-10, +10] around >= 3% single-day drops
        event_slices: List[pd.DataFrame] = []
        for _, grp in merged.groupby("spec_id"):
            grp = grp.reset_index(drop=True)
            shock_indices = grp.index[
                grp["underlying_ret"] <= STRESS_DAILY_DROP_THRESHOLD
            ].tolist()
            last_used = -EVENT_WINDOW_HALF_WIDTH - 1

            for shock_i in shock_indices:
                if shock_i - last_used <= EVENT_WINDOW_HALF_WIDTH:
                    continue
                if (
                    shock_i < EVENT_WINDOW_HALF_WIDTH
                    or shock_i + EVENT_WINDOW_HALF_WIDTH >= len(grp)
                ):
                    continue
                last_used = shock_i
                win = grp.iloc[
                    shock_i - EVENT_WINDOW_HALF_WIDTH : shock_i
                    + EVENT_WINDOW_HALF_WIDTH
                    + 1
                ].copy()
                win["rel_day"] = np.arange(
                    -EVENT_WINDOW_HALF_WIDTH, EVENT_WINDOW_HALF_WIDTH + 1
                )
                win["cum_ret_pct"] = (
                    (1.0 + win["underlying_ret"]).cumprod() - 1.0
                ) * PERCENT_MULTIPLIER
                event_slices.append(
                    win[
                        [
                            "rel_day",
                            "cum_ret_pct",
                            "raw_sentiment",
                            "smoothed_sentiment",
                            "active_tilt_shares",
                        ]
                    ]
                )

        if event_slices:
            event_df = (
                pd.concat(event_slices, ignore_index=True)
                .groupby("rel_day", as_index=False)
                .mean()
            )
            timing_stats["stress_events_count"] = float(len(event_slices))
        else:
            event_df = pd.DataFrame()
            timing_stats["stress_events_count"] = ZERO_FLOAT

        return pd.DataFrame(lead_lag_rows), event_df, timing_stats


class ThesisFigureExporter:
    """
    Generates high-resolution (300-DPI) PNG figures and tables for the thesis.

    Why: Uses one shared color palette and clean Matplotlib styling across all
    experimental charts.
    """

    def __init__(self, output_dir: Path, theme: str = FIGURE_THEME) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._pal = DARK_PALETTE if theme == "dark" else LIGHT_PALETTE
        self._configure_matplotlib()

    def _configure_matplotlib(self) -> None:
        """Applies consistent font, grid, and background defaults to Matplotlib."""
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["IBM Plex Sans", "DejaVu Sans", "Arial"],
                "axes.edgecolor": self._pal["grid"],
                "axes.facecolor": self._pal["panel_bg"],
                "figure.facecolor": self._pal["bg"],
                "text.color": self._pal["fg"],
                "axes.labelcolor": self._pal["fg"],
                "xtick.color": self._pal["muted"],
                "ytick.color": self._pal["muted"],
                "grid.color": self._pal["grid"],
                "grid.alpha": 0.45,
                "axes.grid": True,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "figure.dpi": FIGURE_DPI,
            }
        )

    def _save_figure(self, fig: plt.Figure, filename: str) -> Path:
        """Saves a Matplotlib figure as a 300-DPI PNG and frees its memory."""
        path = self._output_dir / filename
        fig.savefig(
            path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor=self._pal["bg"]
        )
        plt.close(fig)
        print(f"  -> Ábra mentve: {path.name}")
        return path

    def export_portfolio_composition(self, contracts_df: pd.DataFrame) -> None:
        """Figure 1: Portfolio breakdown by product type, basket size, and outcome."""
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
        fig.suptitle(
            f"1. Kísérleti BRC-portfólió összetétele "
            f"(n = {len(contracts_df)} szerződés, Trigger BRC nélkül)",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )

        pt_counts = contracts_df["product_type"].value_counts()
        axes[0].bar(
            pt_counts.index,
            pt_counts.values,
            color=[
                self._pal[STRATEGY_FINGPT_CONS],
                self._pal[STRATEGY_FINGPT_BAL],
                self._pal[STRATEGY_FINGPT_AGG],
            ][: len(pt_counts)],
            width=0.55,
        )
        axes[0].set_title("Terméktípusok", fontsize=10.5, fontweight="bold")
        axes[0].set_ylabel("Szerződések száma (db)")
        axes[0].tick_params(axis="x", rotation=12)

        bs_counts = contracts_df["basket_size"].value_counts().sort_index()
        axes[1].bar(
            [f"{k} részvényes" for k in bs_counts.index],
            bs_counts.values,
            color=self._pal[STRATEGY_BS],
            alpha=0.85,
            width=0.52,
        )
        axes[1].set_title(
            "Kosárméret (worst-of)", fontsize=10.5, fontweight="bold"
        )
        axes[1].set_ylabel("Szerződések száma (db)")

        out_counts = contracts_df["outcome"].value_counts()
        out_colors = [
            self._pal["accent_red"]
            if "Knock" in lbl
            else (
                self._pal["accent_amber"]
                if "Super" in lbl
                else self._pal[STRATEGY_FINGPT_BAL]
            )
            for lbl in out_counts.index
        ]
        axes[2].barh(
            out_counts.index, out_counts.values, color=out_colors, height=0.55
        )
        axes[2].set_title(
            "Realizált életciklus-kimenetelek", fontsize=10.5, fontweight="bold"
        )
        axes[2].set_xlabel("Szerződések száma (db)")

        fig.tight_layout()
        self._save_figure(fig, "01_portfoliokonyv_osszetetele.png")

    def export_strategy_comparison(self, summary_df: pd.DataFrame) -> None:
        """Figure 2: Six-strategy Net/Gross PnL, Risk-Return, and Tail Risk."""
        fig, axes = plt.subplots(1, 3, figsize=(16.4, 4.9))
        fig.suptitle(
            "2. A hat fedezési stratégia portfóliószintű teljesítménye (10 bps költség)",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )

        labels = summary_df["Stratégia"].tolist()
        colors = [self._pal[s] for s in ORDERED_STRATEGIES[: len(labels)]]
        x = np.arange(len(labels))
        width = 0.36

        axes[0].bar(
            x - width / 2,
            summary_df["Átlag nettó PnL ($)"],
            width=width,
            color=colors,
            label="Nettó PnL ($)",
        )
        axes[0].bar(
            x + width / 2,
            summary_df["Átlag bruttó PnL ($)"],
            width=width,
            color=colors,
            alpha=0.38,
            edgecolor=self._pal["fg"],
            linewidth=0.7,
            label="Bruttó PnL ($)",
        )
        axes[0].axhline(
            ZERO_FLOAT, color=self._pal["fg"], linewidth=0.9, linestyle="--"
        )
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=24, ha="right", fontsize=8.2)
        axes[0].set_ylabel("Átlagos PnL / szerződés ($ USD)")
        axes[0].set_title(
            "Átlagos nettó és bruttó PnL", fontsize=10.5, fontweight="bold"
        )
        axes[0].legend(fontsize=8)

        # Panel B: Zoomed risk-return scatter for the 5 hedged strategies
        hedged_df = summary_df.iloc[1:].reset_index(drop=True)
        hedged_colors = colors[1 : 1 + len(hedged_df)]
        label_offsets = [
            (8, -12),
            (8, 6),
            (8, 6),
            (-105, -13),
            (8, -12),
        ]

        for i, row in hedged_df.iterrows():
            dx, dy = label_offsets[i % len(label_offsets)]
            axes[1].scatter(
                row["Átlag PnL-vol ($)"],
                row["Átlag nettó PnL ($)"],
                s=135,
                color=hedged_colors[i],
                zorder=4,
                edgecolor=self._pal["bg"],
                linewidth=1.2,
            )
            axes[1].annotate(
                row["Stratégia"],
                (row["Átlag PnL-vol ($)"], row["Átlag nettó PnL ($)"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.0,
            )
        axes[1].margins(x=0.40, y=0.25)
        axes[1].set_xlabel("Átlagos évesített PnL-volatilitás ($ USD)")
        axes[1].set_ylabel("Átlagos nettó PnL ($ USD)")
        axes[1].set_title(
            "Kockázat–hozam (fedezett stratégiák, nagyítva)",
            fontsize=10.0,
            fontweight="bold",
        )

        axes[2].bar(
            x - width / 2,
            summary_df["Átlag Max DD ($)"],
            width=width,
            color=colors,
            label="Átlag Max DD ($)",
        )
        axes[2].bar(
            x + width / 2,
            summary_df["95% CVaR ($)"],
            width=width,
            color=self._pal["accent_red"],
            alpha=0.45,
            label="95% CVaR ($)",
        )
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, rotation=24, ha="right", fontsize=8.2)
        axes[2].set_ylabel("Veszteség ($ USD)")
        axes[2].set_title(
            "Farokkockázat (Max DD és 95% CVaR)", fontsize=10.5, fontweight="bold"
        )
        axes[2].legend(fontsize=8)

        fig.tight_layout(w_pad=2.8)
        self._save_figure(fig, "02_strategiak_osszehasonlitasa.png")

    def export_strategy_summary_table_image(
        self,
        summary_df: pd.DataFrame,
    ) -> Optional[Path]:
        """Renders a clean 9-column academic summary table as a 300-DPI PNG."""
        required_cols = [spec[0] for spec in SUMMARY_TABLE_COLUMNS]
        missing = [c for c in required_cols if c not in summary_df.columns]
        if summary_df.empty or missing:
            print(
                "  -> Táblázatábra kihagyva (hiányzó oszlopok): "
                f"{', '.join(missing)}"
            )
            return None

        bs_label = SHORT_STRATEGY_LABELS[STRATEGY_BS]
        n_contracts = (
            int(summary_df["Szerződések (db)"].iloc[0])
            if "Szerződések (db)" in summary_df.columns
            else len(summary_df)
        )

        cell_text: List[List[str]] = []
        for _, row in summary_df.iterrows():
            strat = str(row["Stratégia"])
            win_txt = (
                "—"
                if strat == bs_label
                else f"{format_hungarian_number(row['Nyerési arány BS ellen (%)'], 1)}%"
            )
            cell_text.append(
                [
                    strat,
                    format_hungarian_number(row["Átlag nettó PnL ($)"], 2),
                    format_hungarian_number(row["Medián nettó PnL ($)"], 2),
                    format_hungarian_number(row["Átlag TC ($)"], 2),
                    format_hungarian_number(row["Átlag PnL-vol ($)"], 2),
                    format_hungarian_number(row["Átlag Max DD ($)"], 2),
                    format_hungarian_number(row["95% CVaR ($)"], 2),
                    format_hungarian_number(row["Átlag forgalom (db)"], 2),
                    win_txt,
                ]
            )

        fig, ax = plt.subplots(figsize=TABLE_FIGSIZE)
        fig.patch.set_facecolor(self._pal["bg"])
        ax.axis("off")

        ax.set_title(
            f"Portfóliószintű fedezési teljesítmény összefoglalása "
            f"(n = {n_contracts} szerződés, {int(DEFAULT_TC_BPS)} bps)",
            fontsize=11.2,
            fontweight="bold",
            color=self._pal["fg"],
            pad=10,
            loc="left",
        )

        table = ax.table(
            cellText=cell_text,
            colLabels=[spec[1] for spec in SUMMARY_TABLE_COLUMNS],
            colWidths=[spec[2] for spec in SUMMARY_TABLE_COLUMNS],
            loc="center",
            cellLoc="right",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(TABLE_FONT_SIZE)
        table.scale(1.0, TABLE_ROW_SCALE_Y)

        last_row_idx = len(summary_df)
        for (row_idx, col_idx), cell in table.get_celld().items():
            cell.set_facecolor(self._pal["bg"])
            cell.PAD = TABLE_CELL_PADDING

            txt = cell.get_text()
            txt.set_color(self._pal["fg"])
            txt.set_ha("left" if col_idx == 0 else "right")

            if row_idx == 0:
                cell.visible_edges = "horizontal"
                cell.set_height(cell.get_height() * TABLE_HEADER_HEIGHT_MULT)
                cell.set_edgecolor(self._pal["fg"])
                cell.set_linewidth(TABLE_RULE_LINE_WIDTH)
                txt.set_fontweight("bold")
                txt.set_fontsize(TABLE_HEADER_FONT_SIZE)
                txt.set_va("center")
            elif row_idx == last_row_idx:
                cell.visible_edges = "B"
                cell.set_edgecolor(self._pal["fg"])
                cell.set_linewidth(TABLE_RULE_LINE_WIDTH)
            else:
                cell.visible_edges = "B"
                cell.set_edgecolor(TABLE_SUBTLE_BORDER)
                cell.set_linewidth(TABLE_GRID_LINE_WIDTH)

        fig.tight_layout()
        return self._save_figure(fig, "02b_strategia_osszesito_tablazat.png")

    def export_pnl_attribution_and_ablation(
        self,
        contracts_df: pd.DataFrame,
        ablation_df: pd.DataFrame,
        regime_df: pd.DataFrame,
    ) -> None:
        """Figure 3: PnL attribution, factorial ablation, and regime breakdown."""
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
        fig.suptitle(
            "3. A teljesítménykülönbség ok-okozati bontása "
            "(FinGPT kiegyensúlyozott vs. Klasszikus Black–Scholes)",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )

        # Panel A: Gross Replication Alpha vs. TC Savings
        gross_alpha = float(contracts_df["delta_gross_pnl"].mean())
        tc_savings = float(contracts_df["tc_savings"].mean())
        net_total = float(contracts_df["delta_net_pnl"].mean())

        comp_labels = [
            "Bruttó fedezési\nalfa ($)",
            "TC-megtakarítás\n($)",
            "Teljes nettó\ntöbblet ($)",
        ]
        comp_vals = [gross_alpha, tc_savings, net_total]
        comp_colors = [
            self._pal[STRATEGY_FINGPT_CONS],
            self._pal["accent_amber"],
            self._pal[STRATEGY_FINGPT_BAL],
        ]
        bars = axes[0].bar(comp_labels, comp_vals, color=comp_colors, width=0.55)
        axes[0].axhline(ZERO_FLOAT, color=self._pal["fg"], linewidth=0.9)
        axes[0].set_title(
            "Bruttó PnL vs. TC-megtakarítás", fontsize=10.5, fontweight="bold"
        )
        axes[0].set_ylabel("Átlagos eltérés / szerződés ($ USD)")
        for b, val in zip(bars, comp_vals):
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                val,
                f"{val:+.2f}$",
                ha="center",
                va="bottom" if val >= ZERO_FLOAT else "top",
                fontsize=8.8,
                fontweight="bold",
            )

        # Panel B: Factorial Ablation and Placebo Test
        if not ablation_df.empty:
            abl_labels = [
                "Statikus\nWW sáv",
                "Tiszta FinGPT\n(sáv nélkül)",
                "Adaptív sáv\n& szinergia",
                "Időzítés vs.\nPlacebo",
                "Teljes FinGPT\n(összes)",
            ]
            abl_vals = [
                float(ablation_df["effect_static_band"].mean()),
                float(ablation_df["effect_pure_fingpt_overlay"].mean()),
                float(ablation_df["effect_adaptive_synergy"].mean()),
                float(ablation_df["effect_timing_vs_placebo"].mean()),
                float(ablation_df["total_delta_pnl"].mean()),
            ]
            abl_colors = [
                self._pal["band_only"],
                self._pal[STRATEGY_FINGPT_CONS],
                self._pal[STRATEGY_FINGPT_AGG],
                self._pal["placebo"],
                self._pal[STRATEGY_FINGPT_BAL],
            ]
            bars_ab = axes[1].bar(
                abl_labels, abl_vals, color=abl_colors, width=0.58
            )
            axes[1].axhline(ZERO_FLOAT, color=self._pal["fg"], linewidth=0.9)
            axes[1].tick_params(axis="x", rotation=16, labelsize=8.0)
            axes[1].set_title(
                "Faktoriális abláció és Placebo-teszt",
                fontsize=10.5,
                fontweight="bold",
            )
            for b, val in zip(bars_ab, abl_vals):
                axes[1].text(
                    b.get_x() + b.get_width() / 2,
                    val,
                    f"{val:+.2f}$",
                    ha="center",
                    va="bottom" if val >= ZERO_FLOAT else "top",
                    fontsize=8.2,
                    fontweight="bold",
                )

        # Panel C: Regime attribution (active hedging days only)
        if not regime_df.empty:
            reg_x = np.arange(len(regime_df))
            w = 0.35
            axes[2].bar(
                reg_x - w / 2,
                regime_df["osszes_delta_gross_pnl"],
                width=w,
                color=self._pal[STRATEGY_FINGPT_CONS],
                label="Bruttó fedezési hatás ($)",
            )
            axes[2].bar(
                reg_x + w / 2,
                regime_df["osszes_tc_megtakaritas"],
                width=w,
                color=self._pal["accent_amber"],
                label="TC-megtakarítás ($)",
            )
            axes[2].axhline(ZERO_FLOAT, color=self._pal["fg"], linewidth=0.9)
            axes[2].set_xticks(reg_x)
            axes[2].set_xticklabels(
                [
                    f"{r}\n({int(n)} nap)"
                    for r, n in zip(
                        regime_df["regime_label"], regime_df["napok"]
                    )
                ],
                fontsize=8.2,
            )
            axes[2].set_ylabel("Összesített portfólió-hatás ($ USD)")
            axes[2].set_title(
                "Többlet forrása aktív rezsimenként",
                fontsize=10.5,
                fontweight="bold",
            )
            axes[2].legend(fontsize=8)

        fig.tight_layout()
        self._save_figure(fig, "03_pnl_attribucio_es_ablacio.png")

    def export_lead_lag_and_event_study(
        self,
        lead_lag_df: pd.DataFrame,
        event_df: pd.DataFrame,
        timing_stats: Dict[str, float],
    ) -> None:
        """Figure 4: Lead-lag correlation and [-10, +10] stress event study."""
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
        hit_rate = timing_stats.get("pure_tilt_hit_rate_pct", ZERO_FLOAT)
        n_events = int(timing_stats.get("stress_events_count", ZERO_FLOAT))
        fig.suptitle(
            f"4. Megelőzte-e a FinGPT a piac reakcióját? "
            f"(Tiszta FinGPT eltérés találati aránya: {hit_rate:.1f}% | "
            f"Stresszesemények: n = {n_events})",
            fontsize=11.8,
            fontweight="bold",
            y=1.03,
        )

        if not lead_lag_df.empty:
            x = np.arange(len(lead_lag_df))
            w = 0.36
            axes[0].bar(
                x - w / 2,
                lead_lag_df["raw_sentiment_corr"],
                width=w,
                color=self._pal[STRATEGY_FINGPT_CONS],
                alpha=0.85,
                label="Nyers napi szentiment",
            )
            axes[0].bar(
                x + w / 2,
                lead_lag_df["ema_sentiment_corr"],
                width=w,
                color=self._pal[STRATEGY_FINGPT_BAL],
                label="EMA-simított szentiment",
            )
            axes[0].axhline(ZERO_FLOAT, color=self._pal["fg"], linewidth=0.9)
            zero_pos = lead_lag_df.index[lead_lag_df["lag_days"] == 0]
            if len(zero_pos) > 0:
                axes[0].axvline(
                    float(zero_pos[0]) + 0.5,
                    color=self._pal["accent_red"],
                    linestyle="--",
                    linewidth=1.1,
                )
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(lead_lag_df["lag_days"].astype(str))
            axes[0].set_xlabel(
                "Eltolás k (nap): k ≤ 0 múltbeli/aznapi | k > 0 jövőbeli hozam"
            )
            axes[0].set_ylabel("Korreláció: Corr(Szentiment_t, Hozam_{t+k})")
            axes[0].set_title(
                "Lead–Lag keresztkorreláció", fontsize=10.5, fontweight="bold"
            )
            axes[0].legend(fontsize=8)

        if not event_df.empty:
            ax_l = axes[1]
            ax_r = ax_l.twinx()
            ax_r.spines["top"].set_visible(False)

            l1 = ax_l.plot(
                event_df["rel_day"],
                event_df["cum_ret_pct"],
                color=self._pal[STRATEGY_BS],
                linewidth=2.3,
                label="Mögöttes kumulált hozam (%)",
            )
            l2 = ax_r.plot(
                event_df["rel_day"],
                event_df["smoothed_sentiment"],
                color=self._pal[STRATEGY_FINGPT_BAL],
                linewidth=2.2,
                linestyle="--",
                label="FinGPT EMA-szentiment [-1..+1]",
            )
            l3 = ax_r.plot(
                event_df["rel_day"],
                event_df["raw_sentiment"],
                color=self._pal[STRATEGY_FINGPT_CONS],
                linewidth=1.3,
                linestyle=":",
                alpha=0.85,
                label="Nyers napi szentiment",
            )
            ax_l.axvline(
                0,
                color=self._pal["accent_red"],
                linestyle=":",
                linewidth=1.4,
            )
            ax_l.set_xlabel(
                "Relatív kereskedési nap a ≥ 3%-os eséshez képest (t)"
            )
            ax_l.set_ylabel("Kumulált hozam (%)")
            ax_r.set_ylabel(
                "Átlagos szentiment [-1..+1]",
                color=self._pal[STRATEGY_FINGPT_BAL],
            )
            ax_l.set_title(
                "Stressz-eseménytanulmány (t-10 ... t+10 nap)",
                fontsize=10.5,
                fontweight="bold",
            )

            lines = l1 + l2 + l3
            ax_l.legend(
                lines,
                [ln.get_label() for ln in lines],
                loc="lower left",
                fontsize=8.0,
            )

        fig.tight_layout()
        self._save_figure(fig, "04_fingpt_idozites_es_esemenytanulmany.png")

    def export_product_and_outcome_breakdown(
        self, contracts_df: pd.DataFrame
    ) -> None:
        """Figure 5: Balanced FinGPT PnL difference by product type and outcome."""
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))
        fig.suptitle(
            "5. A FinGPT kiegyensúlyozott stratégia többlete (ΔPnL = FinGPT − BS) bontásban",
            fontsize=12.0,
            fontweight="bold",
            y=1.03,
        )

        p_types = [
            pt
            for pt in PRODUCT_TYPE_LABELS.values()
            if pt in contracts_df["product_type"].values
        ]
        data_pt = [
            contracts_df.loc[
                contracts_df["product_type"] == pt, "delta_net_pnl"
            ].values
            for pt in p_types
        ]
        bp1 = axes[0].boxplot(data_pt, patch_artist=True)
        axes[0].set_xticklabels(p_types)
        for patch, col in zip(
            bp1["boxes"],
            [
                self._pal[STRATEGY_FINGPT_CONS],
                self._pal[STRATEGY_FINGPT_BAL],
                self._pal[STRATEGY_FINGPT_AGG],
            ],
        ):
            patch.set_facecolor(col)
            patch.set_alpha(0.55)
        axes[0].axhline(
            ZERO_FLOAT,
            color=self._pal["accent_red"],
            linestyle="--",
            linewidth=1.1,
        )
        axes[0].set_ylabel("Δ Nettó PnL (FinGPT − BS, $ USD)")
        axes[0].set_title(
            "Terméktípusonkénti eloszlás", fontsize=10.5, fontweight="bold"
        )

        outcomes = contracts_df["outcome"].unique().tolist()
        data_out = [
            contracts_df.loc[
                contracts_df["outcome"] == oc, "delta_net_pnl"
            ].values
            for oc in outcomes
        ]
        bp2 = axes[1].boxplot(data_out, patch_artist=True)
        axes[1].set_xticklabels(outcomes, rotation=12)
        for patch in bp2["boxes"]:
            patch.set_facecolor(self._pal[STRATEGY_FINGPT_BAL])
            patch.set_alpha(0.50)
        axes[1].axhline(
            ZERO_FLOAT,
            color=self._pal["accent_red"],
            linestyle="--",
            linewidth=1.1,
        )
        axes[1].set_ylabel("Δ Nettó PnL (FinGPT − BS, $ USD)")
        axes[1].set_title(
            "Életciklus-kimenetel szerinti eloszlás",
            fontsize=10.5,
            fontweight="bold",
        )

        fig.tight_layout()
        self._save_figure(fig, "05_termektipus_es_rezsim_bontas.png")

    def export_tc_sensitivity_and_cumulative_pnl(
        self,
        tc_df: pd.DataFrame,
        daily_df: pd.DataFrame,
    ) -> None:
        """Figure 6: Transaction cost sensitivity (0-30 bps) and cumulative PnL."""
        fig, axes = plt.subplots(1, 2, figsize=(15.4, 4.9))
        fig.suptitle(
            "6. Tranzakciósköltség-érzékenység (ablációval) és kumulált portfólió PnL",
            fontsize=12.0,
            fontweight="bold",
            y=1.03,
        )

        if not tc_df.empty:
            piv = tc_df.groupby(["tc_bps", "strategy"], as_index=False)[
                "final_net_pnl"
            ].mean()
            tc_style = [
                (STRATEGY_BS, "Black–Scholes Δ", self._pal[STRATEGY_BS], "-", 2.0),
                (
                    STRATEGY_STATIC_BAND,
                    "Statikus WW sáv (csak sáv)",
                    self._pal["band_only"],
                    "--",
                    1.9,
                ),
                (
                    STRATEGY_PURE_FINGPT,
                    "Tiszta FinGPT (sáv nélkül)",
                    self._pal[STRATEGY_FINGPT_CONS],
                    ":",
                    2.0,
                ),
                (
                    STRATEGY_FINGPT_BAL,
                    "FinGPT kiegyensúlyozott (teljes)",
                    self._pal[STRATEGY_FINGPT_BAL],
                    "-",
                    2.5,
                ),
                (
                    STRATEGY_FINGPT_RICH,
                    "FinGPT gazdag (kiegy.)",
                    self._pal[STRATEGY_FINGPT_RICH],
                    "-.",
                    2.0,
                ),
            ]
            for key, lbl, col, ls, lw in tc_style:
                sub = piv.loc[piv["strategy"] == key].sort_values("tc_bps")
                if sub.empty:
                    continue
                axes[0].plot(
                    sub["tc_bps"],
                    sub["final_net_pnl"],
                    marker="o",
                    linestyle=ls,
                    linewidth=lw,
                    color=col,
                    label=lbl,
                )
            axes[0].axhline(
                ZERO_FLOAT,
                color=self._pal["muted"],
                linestyle=":",
                linewidth=0.9,
            )
            axes[0].set_xlabel("Proporcionális tranzakciós költség (bps)")
            axes[0].set_ylabel("Átlagos nettó PnL / szerződés ($ USD)")
            axes[0].set_title(
                "Költségérzékenység (0 bps = tiszta bruttó PnL)",
                fontsize=10.5,
                fontweight="bold",
            )
            axes[0].legend(fontsize=7.8)

        if not daily_df.empty:
            n_contracts = int(daily_df["spec_id"].nunique())
            for strat in ORDERED_STRATEGIES:
                sub = daily_df.loc[daily_df["strategy"] == strat]
                if sub.empty:
                    continue
                piv_pnl = (
                    sub.pivot_table(
                        index="date",
                        columns="spec_id",
                        values="cum_net_pnl",
                        aggfunc="last",
                    )
                    .sort_index()
                    .ffill()
                    .fillna(ZERO_FLOAT)
                )
                port_series = piv_pnl.sum(axis=1)
                line_w = (
                    2.4
                    if strat == STRATEGY_FINGPT_BAL
                    else (2.0 if strat == STRATEGY_FINGPT_RICH else 1.6)
                )
                line_s = (
                    "--"
                    if strat == STRATEGY_UNHEDGED
                    else ("-." if strat == STRATEGY_FINGPT_RICH else "-")
                )
                axes[1].plot(
                    port_series.index,
                    port_series.values,
                    linewidth=line_w,
                    linestyle=line_s,
                    color=self._pal[strat],
                    label=SHORT_STRATEGY_LABELS[strat],
                )
            axes[1].axhline(
                ZERO_FLOAT,
                color=self._pal["muted"],
                linestyle=":",
                linewidth=0.9,
            )
            axes[1].set_xlabel("Kereskedési dátum")
            axes[1].set_ylabel("Kumulált portfólió nettó PnL ($ USD)")
            axes[1].set_title(
                f"Teljes portfólió (n = {n_contracts}) kumulált PnL idősora",
                fontsize=10.5,
                fontweight="bold",
            )
            axes[1].tick_params(axis="x", rotation=20)
            axes[1].legend(fontsize=7.8, loc="lower left")

        fig.tight_layout()
        self._save_figure(fig, "06_koltseg_erzekenyseg_es_kumulalt_pnl.png")


def export_tables_to_csv(tables: Dict[str, pd.DataFrame]) -> None:
    """Saves all experimental result DataFrames as UTF-8 BOM CSV files."""
    for filename, df in tables.items():
        df.to_csv(TABLES_DIR / filename, index=False, encoding="utf-8-sig")


def print_console_summaries(
    summary_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    coverage_summary_df: pd.DataFrame,
    timing_stats: Dict[str, float],
    market_regime_df: pd.DataFrame,
    basket_size_df: pd.DataFrame,
) -> None:
    """Prints the main experimental tables and statistics to stdout."""
    print("\n=== 1. STRATÉGIÁK ÖSSZEFOGLALÓ TÁBLÁZATA (10 bps) ===")
    print(summary_df.to_string(index=False))

    print("\n=== 2. OK-OKOZATI ABLÁCIÓ ÉS PLACEBO-TESZT (ÁTLAG / SZERZŐDÉS, $) ===")
    ab_means = ablation_df[
        [
            "effect_static_band",
            "effect_pure_fingpt_overlay",
            "effect_adaptive_synergy",
            "effect_timing_vs_placebo",
            "total_delta_pnl",
        ]
    ].mean()
    print(ab_means.to_string())

    print("\n=== 3. REZSIMBONTÁS (AKTÍV NAPOK) ===")
    print(regime_df.to_string(index=False))

    print("\n=== 4. SZENTIMENT-LEFEDETTSÉG BONTÁSA ===")
    print(coverage_summary_df.to_string(index=False))

    print("\n=== 5. IDŐZÍTÉSI MUTATÓK ===")
    print(timing_stats)

    print("\n=== 6. PIACI REZSIM BONTÁS (2022 MEDVEPIAC VS. 2023–2024 BIKAPIAC) ===")
    print(market_regime_df.to_string(index=False))

    print("\n=== 7. KOSÁRMÉRET SZERINTI BONTÁS (1 / 2 / 3 RÉSZVÉNY) ===")
    print(basket_size_df.to_string(index=False))


def main() -> None:
    """Runs the 60-contract study, exports CSV tables, and generates thesis figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_app_parity_config()
    provider = HistoricalMarketDataProvider()
    catalog = UniverseCatalogService(provider=provider)
    theta_service = ThetaDataOptionService(prefer_live_api=False)

    specs = build_diversified_contract_specs()
    runner = PortfolioExperimentRunner(
        catalog=catalog,
        theta_service=theta_service,
        cfg=cfg,
    )
    results = runner.run_all(specs)

    contracts_df = results["contracts"]
    strategies_df = results["strategies"]
    ablation_df = results["ablations"]
    tc_df = results["tc_sensitivity"]
    daily_df = results["daily"]
    pure_overlay_daily = results["pure_overlay_daily"]

    if contracts_df.empty:
        print("Nem sikerült egyetlen szerződést sem kiértékelni.")
        return

    summary_df = AttributionAnalyzer.build_strategy_summary_table(strategies_df)
    regime_df = AttributionAnalyzer.build_regime_attribution(daily_df)
    lead_lag_df, event_df, timing_stats = (
        AttributionAnalyzer.analyze_lead_lag_and_events(
            daily_df=daily_df,
            pure_overlay_daily=pure_overlay_daily,
        )
    )

    coverage_summary_df = contracts_df.groupby(
        "sentiment_coverage", as_index=False
    ).agg(
        szerzodesek=("spec_id", "count"),
        atlag_delta_net_pnl=("delta_net_pnl", "mean"),
        atlag_delta_gross_pnl=("delta_gross_pnl", "mean"),
        atlag_tc_megtakaritas=("tc_savings", "mean"),
    )

    market_regime_df = contracts_df.groupby(
        "market_regime", as_index=False
    ).agg(
        szerzodesek=("spec_id", "count"),
        knock_in_esetek=("knock_in_days", lambda s: int((s > 0).sum())),
        super_delta_esetek=("super_delta_days", lambda s: int((s > 0).sum())),
        atlag_bs_pnl=("bs_net_pnl", "mean"),
        atlag_fingpt_bal_pnl=("fingpt_bal_net_pnl", "mean"),
        atlag_fingpt_rich_pnl=("fingpt_rich_net_pnl", "mean"),
        atlag_delta_net_pnl=("delta_net_pnl", "mean"),
        atlag_delta_rich_pnl=("delta_rich_net_pnl", "mean"),
        atlag_delta_gross_pnl=("delta_gross_pnl", "mean"),
        atlag_tc_megtakaritas=("tc_savings", "mean"),
    )

    basket_size_df = AttributionAnalyzer.build_basket_size_breakdown(
        contracts_df
    )

    export_tables_to_csv(
        {
            "contracts_overview.csv": contracts_df,
            "strategy_summary.csv": summary_df,
            "ablation_and_placebo.csv": ablation_df,
            "regime_attribution.csv": regime_df,
            "lead_lag_correlations.csv": lead_lag_df,
            "sentiment_coverage_split.csv": coverage_summary_df,
            "tc_sensitivity.csv": tc_df,
            "market_regime_split.csv": market_regime_df,
            BASKET_SIZE_SPLIT_CSV: basket_size_df,
        }
    )

    print_console_summaries(
        summary_df=summary_df,
        ablation_df=ablation_df,
        regime_df=regime_df,
        coverage_summary_df=coverage_summary_df,
        timing_stats=timing_stats,
        market_regime_df=market_regime_df,
        basket_size_df=basket_size_df,
    )

    exporter = ThesisFigureExporter(output_dir=FIGURES_DIR, theme=FIGURE_THEME)
    exporter.export_portfolio_composition(contracts_df)
    exporter.export_strategy_comparison(summary_df)
    exporter.export_strategy_summary_table_image(summary_df)
    exporter.export_pnl_attribution_and_ablation(
        contracts_df, ablation_df, regime_df
    )
    exporter.export_lead_lag_and_event_study(
        lead_lag_df, event_df, timing_stats
    )
    exporter.export_product_and_outcome_breakdown(contracts_df)
    exporter.export_tc_sensitivity_and_cumulative_pnl(tc_df, daily_df)

    print(f"\nKész! Ábrák: {FIGURES_DIR}\nTáblázatok: {TABLES_DIR}")


if __name__ == "__main__":
    main()