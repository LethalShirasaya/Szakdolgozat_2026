"""
Module: app
Description: Interactive Streamlit web application for BRC structuring,
             stock selection across 30 large-cap US equities (2022-2025),
             lifecycle monitoring, hedging strategy comparison, and
             portfolio-level risk management.
"""

from dataclasses import dataclass
from datetime import date, timedelta
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from scripts.rich_sentiment_helper import (
    RichSentimentCacheLoader,
    RichSignalPortfolioHedger,
)
from src.data.market_data import (
    CACHE_DIRECTORY_PATH,
    HistoricalAssetData,
    HistoricalMarketDataProvider,
    TRADING_DAYS_PER_YEAR,
)
from src.data.product_models import BrcType, StructuredBrcTerms
from src.data.universe import UNIVERSE_BY_TICKER, UniverseCatalogService
from src.hedging.greeks_calculator import BasketGreeksSnapshot, GreeksCalculator
from src.hedging.portfolio_hedger import (
    DailyHedgingStepRecord,
    HedgingBacktestSummary,
    SellSidePortfolioHedger,
)
from src.hedging.sentiment_engine import (
    DEFAULT_CLIFF_DAMPENING_BETA,
    DEFAULT_EMA_SMOOTHING_FACTOR,
    DEFAULT_PRE_HEDGE_ALPHA,
    REGIME_KNOCKED_IN,
    REGIME_SUPER_DELTA_CLIFF,
    SentimentHedgingEngine,
)
from src.pricing.brc_generator import (
    ArchetypeValuationMetrics,
    BrcProductGenerator,
)
from src.pricing.lifecycle_analyzer import (
    BrcLifecycleAnalyzer,
    LifecycleEvaluationResult,
)
from src.services.thetadata_service import (
    OptionChainSkewSnapshot,
    ThetaDataOptionService,
)

logger = logging.getLogger(__name__)

# Application layout and simulation clock constants
APP_TITLE = "BRC-kibocsátó és FinGPT fedező rendszer"
MIN_SIMULATION_DATE = date(2022, 1, 3)
MAX_SIMULATION_DATE = date(2025, 3, 20)
DEFAULT_SIMULATION_DATE = date(2023, 9, 13)

GRID_COLUMNS_COUNT = 6
GRID_ROWS_COUNT = 5
MIN_UNDERLYINGS = 1
MAX_UNDERLYINGS = 3
DEFAULT_SELECTED_TICKERS = ["AAPL"]

SORT_BY_SECTOR = "Szektor szerint"
SORT_BY_VOL_DESC = "Volatilitás (csökkenő)"
SORT_BY_TICKER_ASC = "Ticker (A–Z)"

# Hungarian translations and canonical display order for GICS sectors
SECTOR_NAME_HU: Dict[str, str] = {
    "Technology": "Technológia",
    "Healthcare": "Egészségügy",
    "Financials": "Pénzügy",
    "Consumer Discretionary": "Ciklikus fogyasztás",
    "Communication Services": "Kommunikáció",
    "Consumer Staples": "Alapvető fogyasztás",
    "Energy": "Energia",
}

# Stock matrix palette (alternating white and light blue borders)
TILE_CARD_BG = "#121721"
TILE_CARD_HOVER_BG = "#1A2230"
TILE_BORDER_WHITE = "#FFFFFF"
TILE_BORDER_LIGHT_BLUE = "#83C9FF"
SELECTED_CARD_ACCENT = "#FF4B4B"
SELECTED_CARD_BG = "#241317"
SELECTED_CARD_HOVER_BG = "#2E181D"

# Keeps the first line in Tab 1 charts matched to the light-blue tile border
PREVIEW_CHART_COLORWAY: Tuple[str, ...] = (
    TILE_BORDER_LIGHT_BLUE,
    "#0068C9",
    "#FFABAB",
)

# Font stacks with safe offline fallbacks
UI_SERIF_FONT_STACK = '"IBM Plex Serif", Georgia, "Times New Roman", serif'
UI_MONO_FONT_STACK = '"IBM Plex Mono", "Consolas", "Liberation Mono", monospace'
UI_SANS_FONT_STACK = UI_SERIF_FONT_STACK
GOOGLE_FONTS_IMPORT_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Mono:wght@400;500;600&"
    "family=IBM+Plex+Sans:wght@400;500;600;700&"
    "family=IBM+Plex+Serif:wght@500;600;700&display=swap"
)

VOL_MODE_BARRIER_SKEW = "Barrier skew IV"
VOL_MODE_ATM = "ATM IV (100%)"

COUPON_FREQUENCY_LABELS: Dict[str, str] = {
    "quarterly": "Negyedéves",
    "semiannually": "Féléves",
    "annually": "Éves",
}

MIN_BARRIER_PCT = 50
MAX_BARRIER_PCT = 85
DEFAULT_BARRIER_PCT = 60

TENOR_OPTIONS_YEARS: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
DEFAULT_TENOR_INDEX = 4  # 1.5 years
DEFAULT_NOMINAL_USD = 1000.0
DEFAULT_FALLBACK_VOL = 0.25
DEFAULT_FALLBACK_RF_RATE = 0.045
UI_MC_SIMULATION_COUNT = 25_000
PERCENT_MULTIPLIER = 100.0
CALENDAR_DAYS_PER_YEAR = 365
HEDGING_CRN_SIMULATION_COUNT = 4_000
MIN_SPOT_FLOOR = 0.01

# Plotly layout constants to keep chart titles cleanly above legends
CHART_TITLE_Y = 0.97
CHART_TITLE_FONT_SIZE = 14
CHART_LEGEND_Y = 1.03
CHART_LEGEND_FONT_SIZE = 11
CHART_MARGIN_NO_LEGEND_TOP = 68
CHART_MARGIN_STANDARD_TOP = 96
CHART_MARGIN_MULTI_LEGEND_TOP = 158

SENTIMENT_COLUMN_CANDIDATES: Sequence[str] = (
    "fingpt_sentiment",
    "sentiment_score",
    "news_sentiment",
)
EPOCH_MS_MULTIPLIER = 1000.0

ARCHETYPE_DISPLAY_LABELS: Dict[BrcType, str] = {
    BrcType.STANDARD: "Standard (fix)",
    BrcType.AUTOCALLABLE: "Autocallable",
    BrcType.TRIGGER: "Trigger / express",
    BrcType.CALLABLE: "Issuer callable",
}

ISSUABLE_BRC_TYPES: Tuple[BrcType, ...] = (
    BrcType.STANDARD,
    BrcType.AUTOCALLABLE,
    BrcType.CALLABLE,
)

RICH_SIGNALS_CHECKBOX_LABEL = (
    "Bővített FinGPT-jelek használata "
    "(eseménysúlyozás, hírvolumen, megosztottság)"
)
RICH_SIGNALS_CHECKBOX_HELP = (
    "Bekapcsolva a rendszer nagyobb súlyt ad a fontos vállalati eseményeknek "
    "(pl. gyorsjelentés, per), figyeli a szokatlanul magas napi hírszámot, "
    "és óvatosabban reagál, ha a napi hírek ellentmondásosak."
)

# FinGPT profile parameters (shared with scripts/run_thesis_experiment.py)
FINGPT_CONS_ALPHA = 0.20
FINGPT_CONS_BETA = 0.48
FINGPT_CONS_EMA = 0.25
FINGPT_CONS_BAND = 0.038

FINGPT_BAL_BAND = 0.022

FINGPT_AGG_ALPHA = 0.58
FINGPT_AGG_BETA = 0.88
FINGPT_AGG_EMA = 0.55
FINGPT_AGG_BAND = 0.010

# Tab 3 slider bounds for the reference balanced FinGPT profile
HEDGE_ALPHA_MIN = 0.00
HEDGE_ALPHA_MAX = 0.70
HEDGE_ALPHA_STEP = 0.05
HEDGE_BETA_MIN = 0.00
HEDGE_BETA_MAX = 1.00
HEDGE_BETA_STEP = 0.05

HORIZON_FINAL_MATURITY = "final_maturity"
HORIZON_DATE_SLIDER = "date_slider"

# Shared colors for Tab 2 first- and second-order Greeks charts
GREEKS_PRIMARY_LINE_COLOR = "#38BDF8"
GREEKS_SECONDARY_LINE_COLOR = "#A855F7"
GREEKS_CURSOR_LINE_COLOR = "#E2E8F0"
GREEKS_ISSUER_ROLE_LABEL = "kibocsátó bank (sell-side / long DIP)"

# Readable Hungarian labels for active hedge regimes in the Tab 3 audit table
REGIME_LABELS_HU: Dict[str, str] = {
    "SUB_CONVERSION_ZONE": "Normál zóna (korlát felett)",
    REGIME_SUPER_DELTA_CLIFF: "Kritikus zóna (super-delta)",
    REGIME_KNOCKED_IN: "Korlátáttörés után (knock-in)",
    "EARLY_CALLED_UNWOUND": "Korán visszahívva (lezárva)",
}


def _fmt_hu_decimal(value: float, decimals: int = 2) -> str:
    """Formats a float with a Hungarian decimal comma for UI labels."""
    return f"{value:.{decimals}f}".replace(".", ",")


STRATEGY_UNHEDGED_LABEL = "1. Fedezetlen (unhedged)"
STRATEGY_BS_LABEL = "2. Klasszikus Black–Scholes delta"
STRATEGY_FINGPT_CONS_LABEL = (
    f"3. FinGPT konzervatív (α={_fmt_hu_decimal(FINGPT_CONS_ALPHA)}, "
    f"β={_fmt_hu_decimal(FINGPT_CONS_BETA)})"
)
STRATEGY_FINGPT_BAL_LABEL = (
    f"4. FinGPT kiegyensúlyozott (α={_fmt_hu_decimal(DEFAULT_PRE_HEDGE_ALPHA)}, "
    f"β={_fmt_hu_decimal(DEFAULT_CLIFF_DAMPENING_BETA)})"
)
STRATEGY_FINGPT_AGG_LABEL = (
    f"5. FinGPT agresszív (α={_fmt_hu_decimal(FINGPT_AGG_ALPHA)}, "
    f"β={_fmt_hu_decimal(FINGPT_AGG_BETA)})"
)

HEDGING_STRATEGY_COLORS: Dict[str, str] = {
    STRATEGY_UNHEDGED_LABEL: "#94A3B8",
    STRATEGY_BS_LABEL: "#FFFFFF",
    STRATEGY_FINGPT_CONS_LABEL: "#38BDF8",
    STRATEGY_FINGPT_BAL_LABEL: "#10B981",
    STRATEGY_FINGPT_AGG_LABEL: "#A855F7",
}

# Portfolio status labels
ACTIVE_STATUS_LABEL = "Aktív (korlát érintetlen)"
KNOCKED_IN_STATUS_LABEL = "Knock-in aktív"
CALLED_STATUS_LABEL = "Korán visszahívva (100% névértéken)"
MATURED_PAR_STATUS_LABEL = "Lejárt (100% névértéken)"
MATURED_KNOCKED_STATUS_LABEL = "Lejárt (korláttöréssel)"
PENDING_ISSUANCE_LABEL_PREFIX = "Még nem kibocsátott"

DEFAULT_PORTFOLIO_TC_BPS = 10.0
DEFAULT_PORTFOLIO_ALPHA_SCALE = 1.0
DEFAULT_PORTFOLIO_BETA_SCALE = 1.0
GAMMA_VANNA_PCT_SCALE = 0.01

SENTIMENT_MIN_BOUND = -1.0
SENTIMENT_MAX_BOUND = 1.0
NEUTRAL_FILL_SCORE = 0.0
NEUTRAL_DILUTION_WEIGHT = 0.25

PROJECT_ROOT_DIR = Path(__file__).resolve().parent
PRE_FIXING_LOOKBACK_DAYS = 4
SENTIMENT_PARQUET_SUFFIX = "_fingpt_sentiment_cache.parquet"
SENTIMENT_SEARCH_DIRECTORIES: Tuple[Path, ...] = (
    CACHE_DIRECTORY_PATH,
    PROJECT_ROOT_DIR / "data" / "raw",
    PROJECT_ROOT_DIR / "data" / "sentiment",
    PROJECT_ROOT_DIR / "data" / "cache",
    Path("data/raw"),
    Path("data/sentiment"),
)

# Benchmark BRC presets available across Tabs 2, 3, and 4
BENCHMARK_PRESETS: Sequence[Tuple[str, List[str], str, float, float, BrcType]] = (
    ("UBS Apple 6,50% (CH1289977048)", ["AAPL"], "2023-09-13", 0.55, 1.5, BrcType.STANDARD),
    ("UBS NVIDIA 15,00% (CH1379187250)", ["NVDA"], "2024-10-02", 0.55, 1.0, BrcType.STANDARD),
    (
        "Julius Baer callable 10,00%",
        ["AAPL", "MSFT", "AMZN"],
        "2024-04-30",
        0.50,
        1.0,
        BrcType.CALLABLE,
    ),
    (
        "UBS worst-of 10,40% (CH1399952185)",
        ["MSFT", "AMZN", "GOOGL"],
        "2024-11-15",
        0.55,
        1.0,
        BrcType.STANDARD,
    ),
)

# Column names for cross-contract underlying netting tables and charts
COL_TICKER = "Részvény (worst-of)"
COL_COMPANY = "Vállalat"
COL_SECTOR = "Szektor"
COL_ACTIVE_COUNT = "Aktív BRC (db)"
COL_ACTIVE_NOMINAL = "Aktív névérték ($)"
COL_UNHEDGED_DIP = "Beágyazott DIP értéke ($)"
COL_CURR_HEDGE = "Aktuális fedezet ($ |Δ|)"
COL_PEAK_HEDGE = "Csúcsfedezet (max. $ |Δ|)"
COL_NET_GAMMA = "Gamma-kitettség ($ / 1% mozgás)"
COL_NET_VEGA = "Vega-kitettség ($ / +1% vol.)"
COL_CURR_SHARES = "Aktuális fedezeti részvény (db)"
COL_PEAK_SHARES = "Csúcs fedezeti részvény (db)"

# Per-BRC grouped bar chart layout constants (Tab 4)
PER_BRC_BAR_CHART_HEIGHT = 480
PER_BRC_BAR_TOP_MARGIN = 112
PER_BRC_BAR_BOTTOM_MARGIN = 92
PER_BRC_BAR_MAX_TEXT_COUNT = 6
PER_BRC_Y_PADDING_RATIO = 0.24
PER_BRC_MIN_Y_PADDING = 4.0
PER_BRC_BAR_GAP = 0.24
PER_BRC_BAR_GROUP_GAP = 0.06
PER_BRC_BAR_TEXT_FONT_SIZE = 9.5
PER_BRC_AXIS_TICK_FONT_SIZE = 9.2
PER_BRC_AXIS_TITLE_STANDOFF = 12
PER_BRC_SINGLE_LINE_MAX_TICKERS = 2
PER_BRC_TILT_ANGLE_LARGE_BOOK = -25
ZERO_BASELINE = 0.0


def _clean_signed_zero(value: float, tol: float = 1e-9) -> float:
    """Replaces near-zero negative floats (-0.0000) with plain 0.0 for display."""
    return 0.0 if abs(value) < tol else float(value)


def format_signed_usd_delta(value: float, suffix: str = "") -> str:
    """
    Formats a signed USD delta string starting directly with '+' or '-'.

    Why: Streamlit's st.metric chooses green/red coloring from the first
    character, and using 'USD' instead of '$' avoids accidental LaTeX parsing.
    """
    sign_prefix = "+" if value >= 0.0 else "-"
    formatted = f"{sign_prefix}{abs(value):,.2f} USD"
    return f"{formatted} {suffix}".strip() if suffix else formatted


def _get_active_portfolio_contracts() -> List[StructuredBrcTerms]:
    """Returns issued contracts plus the latest priced contract if not yet saved."""
    portfolio: List[StructuredBrcTerms] = list(
        st.session_state.get("issued_portfolio", [])
    )
    last_priced: Optional[StructuredBrcTerms] = st.session_state.get(
        "latest_priced_contract"
    )
    if last_priced is not None and all(
        p.isin != last_priced.isin for p in portfolio
    ):
        portfolio.insert(0, last_priced)
    return portfolio


def _format_contract_option(
    isin_code: str,
    portfolio: Sequence[StructuredBrcTerms],
) -> str:
    """Formats a BRC summary label for Tab 2 and Tab 3 contract dropdowns."""
    contract = next((p for p in portfolio if p.isin == isin_code), None)
    if contract is None:
        return isin_code
    tickers_str = ", ".join(u.ticker for u in contract.underlyings)
    coupon_pct = contract.coupon_rate * PERCENT_MULTIPLIER
    barrier_pct = contract.underlyings[0].barrier_percent * PERCENT_MULTIPLIER
    return (
        f"{contract.isin} — {tickers_str} | "
        f"Kupon: {coupon_pct:.2f}% | Korlát: {barrier_pct:.0f}%"
    )


def build_ticker_color_map(tickers: Sequence[str]) -> Dict[str, str]:
    """
    Assigns fixed hex colors to the selected tickers from the preview palette.

    Why: Keeps the same stock colored identically across both Tab 1 charts.
    """
    palette_len = len(PREVIEW_CHART_COLORWAY)
    return {
        ticker: PREVIEW_CHART_COLORWAY[idx % palette_len]
        for idx, ticker in enumerate(tickers)
    }


def apply_institutional_chart_style(fig: go.Figure) -> go.Figure:
    """
    Applies the app's unified typography to a Plotly figure.

    Why: Page-level CSS does not style Plotly SVG text directly, so fonts
    must be set on the Plotly layout object.
    """
    fig.update_layout(
        font=dict(
            family=UI_SANS_FONT_STACK,
            size=12,
            color="#E2E8F0",
        ),
        hoverlabel=dict(
            font=dict(family=UI_MONO_FONT_STACK, size=11),
        ),
    )
    return fig


def translate_sector_name(sector_en: str) -> str:
    """Translates an English GICS sector name to Hungarian."""
    return SECTOR_NAME_HU.get(sector_en, sector_en)


def format_product_type_alias(product_type: object) -> str:
    """
    Converts a BrcType enum or string into a short label for tables and charts.

    Why: Reuses ARCHETYPE_DISPLAY_LABELS so product labels stay consistent
    without maintaining a second mapping dictionary.
    """
    if isinstance(product_type, BrcType):
        resolved_type = product_type
    else:
        try:
            resolved_type = BrcType(str(product_type))
        except ValueError:
            return str(product_type)

    display_label = ARCHETYPE_DISPLAY_LABELS.get(
        resolved_type, resolved_type.value
    )
    cleaned = display_label.split("(")[0].split("/")[0].strip()
    if cleaned.lower().startswith("issuer "):
        cleaned = cleaned[len("issuer ") :].strip().capitalize()
    return cleaned


def shorten_strategy_legend_label(strategy_label: str) -> str:
    """
    Removes leading numbers and parenthetical parameters from strategy names.

    Why: Keeps grouped bar chart legends compact and readable in Tab 4.
    """
    if strategy_label == STRATEGY_BS_LABEL:
        return "Black–Scholes Δ"

    no_prefix = (
        strategy_label.split(". ", 1)[1]
        if ". " in strategy_label
        else strategy_label
    )
    return no_prefix.split("(")[0].strip()


def build_compact_brc_axis_label(
    contract: StructuredBrcTerms,
    occurrence_idx: int = 0,
) -> str:
    """
    Builds a narrow multi-line x-axis label for a BRC contract.

    Why: Wraps 3-stock baskets onto two lines so adjacent labels do not overlap.
    """
    tickers = [u.ticker for u in contract.underlyings]
    if len(tickers) <= PER_BRC_SINGLE_LINE_MAX_TICKERS:
        tickers_block = "/".join(tickers)
    else:
        tickers_block = f"{tickers[0]}, {tickers[1]},<br>{', '.join(tickers[2:])}"

    type_alias = format_product_type_alias(contract.product_type)
    date_short = contract.initial_fixing_date.strftime("%y.%m.%d")
    suffix = f" #{occurrence_idx + 1}" if occurrence_idx > 0 else ""

    return f"<b>{tickers_block}</b><br>{type_alias}{suffix}<br>{date_short}"


def build_chart_title_layout(title_text: str) -> Dict[str, object]:
    """
    Places the Plotly title at the top of the figure container above the legend.

    Why: Prevents multi-line legends from colliding with the chart title.
    """
    return dict(
        text=title_text,
        x=0.0,
        xanchor="left",
        y=CHART_TITLE_Y,
        yref="container",
        yanchor="top",
        font=dict(family=UI_SERIF_FONT_STACK, size=CHART_TITLE_FONT_SIZE),
    )


def build_horizontal_legend_layout() -> Dict[str, object]:
    """Returns a standard horizontal legend placed just below the chart title."""
    return dict(
        orientation="h",
        yanchor="bottom",
        y=CHART_LEGEND_Y,
        xanchor="left",
        x=0.0,
        font=dict(size=CHART_LEGEND_FONT_SIZE),
    )


@st.cache_resource
def initialize_services() -> Tuple[UniverseCatalogService, ThetaDataOptionService]:
    """
    Creates and caches the market catalog and ThetaData option service.

    Why: Reusing loaded Parquet datasets across Streamlit reruns keeps
    stock selection and date switching responsive.
    """
    provider = HistoricalMarketDataProvider()
    catalog = UniverseCatalogService(provider=provider)
    theta_service = ThetaDataOptionService()
    return catalog, theta_service


@st.cache_resource
def get_rich_sentiment_loader() -> RichSentimentCacheLoader:
    """
    Caches the rich FinGPT feature loader across Streamlit reruns.

    Why: Avoids re-scanning Parquet files whenever the user toggles the
    rich sentiment checkbox on Tabs 3 or 4.
    """
    return RichSentimentCacheLoader()


@st.cache_data(show_spinner=False)
def get_cached_universe_snapshot(simulation_date_str: str) -> pd.DataFrame:
    """Caches the 30-stock risk-return table for a specific simulation date."""
    catalog, _ = initialize_services()
    return catalog.build_universe_snapshot_table(simulation_date=simulation_date_str)


def ensure_session_state_initialized() -> None:
    """
    Initializes Streamlit session_state keys on first page load.

    Why: Preserves selected stocks, issued contracts, and backtest caches
    across button clicks and tab switches.
    """
    if "selected_tickers" not in st.session_state:
        st.session_state["selected_tickers"] = sorted(DEFAULT_SELECTED_TICKERS)
    if "issued_portfolio" not in st.session_state:
        st.session_state["issued_portfolio"] = []
    if "latest_priced_contract" not in st.session_state:
        st.session_state["latest_priced_contract"] = None
    if "latest_priced_metrics" not in st.session_state:
        st.session_state["latest_priced_metrics"] = None
    if "latest_skew_snapshots" not in st.session_state:
        st.session_state["latest_skew_snapshots"] = {}
    if "selected_lifecycle_isin" not in st.session_state:
        st.session_state["selected_lifecycle_isin"] = None
    if "hedging_greeks_cache" not in st.session_state:
        st.session_state["hedging_greeks_cache"] = {}
    if "hedging_results_cache" not in st.session_state:
        st.session_state["hedging_results_cache"] = {}
    if "portfolio_lifecycle_cache" not in st.session_state:
        st.session_state["portfolio_lifecycle_cache"] = {}
    if "issuance_feedback" not in st.session_state:
        st.session_state["issuance_feedback"] = None


def _build_tile_state_selectors(
    marker_class: str,
    states: Sequence[str],
) -> str:
    """
    Builds scoped CSS selectors targeting stock matrix buttons via marker divs.

    Why: Styles only the 6x5 stock grid cards without changing standard buttons.
    """
    selectors: List[str] = []
    for state in states:
        selectors.append(
            f'div[data-testid="stElementContainer"]:has(.{marker_class}) '
            f'+ div[data-testid="stElementContainer"] {state}'
        )
        selectors.append(
            f"div.element-container:has(.{marker_class}) "
            f"+ div.element-container {state}"
        )
        selectors.append(
            f'div[data-testid="stColumn"]:has(.{marker_class}) '
            f'div[data-testid="stButton"] {state}'
        )
    return ",\n".join(selectors)


def inject_global_ui_css() -> None:
    """
    Injects custom CSS for compact spacing, typography, and the 6x5 stock grid.

    Why: Fits the full 30-stock selector cleanly in one screen while keeping
    alternating white/light-blue borders and stable card sizes on click.
    """
    tile_font_rem = "0.665rem"
    tile_sector_font_rem = "0.65rem"
    tile_line_height = "1.24"

    all_states = (
        "button",
        "button:focus",
        "button:focus-visible",
        "button:focus:not(:active)",
        "button:active",
    )
    tile_base = _build_tile_state_selectors("tile-marker", ("button",))
    white_base = _build_tile_state_selectors("tile-alt-white", all_states)
    white_hover = _build_tile_state_selectors("tile-alt-white", ("button:hover",))
    blue_base = _build_tile_state_selectors("tile-alt-blue", all_states)
    blue_hover = _build_tile_state_selectors("tile-alt-blue", ("button:hover",))
    selected_base = _build_tile_state_selectors("tile-selected", all_states)
    selected_hover = _build_tile_state_selectors("tile-selected", ("button:hover",))

    css_block = f"""
    <style>
    @import url('{GOOGLE_FONTS_IMPORT_URL}');

    /* Unified base typography across main view, sidebar, expanders, and popovers */
    html, body,
    div[data-testid="stAppViewContainer"],
    section[data-testid="stSidebar"],
    div[data-testid="stMarkdownContainer"],
    div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stTabs"] div[role="tablist"] button,
    div[data-testid="stWidgetLabel"] p,
    div[data-testid="stRadio"] label p,
    div[data-testid="stCaptionContainer"] p,
    div[data-testid="stAlert"] p,
    div[data-testid="stExpander"] summary p,
    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button,
    div[data-testid="stSelectbox"] div,
    div[data-baseweb="popover"] div,
    div[data-baseweb="popover"] li,
    ul[role="listbox"] li,
    input, textarea, select {{
        font-family: {UI_SANS_FONT_STACK} !important;
        font-variant-numeric: tabular-nums !important;
    }}

    /* Keep Streamlit Material icons intact */
    span[data-testid="stIconMaterial"],
    .material-symbols-rounded,
    .material-icons {{
        font-family: "Material Symbols Rounded", "Material Icons" !important;
    }}

    /* Serif headings across all heading levels (h1-h5) */
    div[data-testid="stMainBlockContainer"] h1,
    div[data-testid="stMainBlockContainer"] h2,
    div[data-testid="stMainBlockContainer"] h3,
    div[data-testid="stMainBlockContainer"] h4,
    div[data-testid="stMainBlockContainer"] h5,
    section[data-testid="stSidebar"] h1 {{
        font-family: {UI_SERIF_FONT_STACK} !important;
        letter-spacing: -0.015em !important;
        font-weight: 600 !important;
    }}

    /* Tabular monospace numbers for KPI metrics, sliders, inputs, and stock cards */
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div,
    div[data-testid="stMetricValue"] *,
    div[data-testid="stMetricDelta"],
    div[data-testid="stMetricDelta"] > div,
    div[data-testid="stMetricDelta"] *,
    div[data-testid="stDateInput"] input,
    div[data-testid="stNumberInput"] input,
    div[data-testid="stSlider"] div[data-testid="stThumbValue"],
    div[data-testid="stSlider"] div[data-testid="stSliderThumbValue"],
    div[data-testid="stColumn"]:has(.tile-marker)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p {{
        font-family: {UI_MONO_FONT_STACK} !important;
        font-variant-numeric: tabular-nums !important;
    }}

    /* Keep bottom sector label on stock tiles in the main text font */
    div[data-testid="stColumn"]:has(.tile-marker)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em {{
        font-family: {UI_SANS_FONT_STACK} !important;
    }}

    /* Tab bar typography */
    div[data-testid="stTabs"] div[role="tablist"] button p {{
        font-size: 0.84rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.015em !important;
    }}

    /* Compact top padding while keeping header menu accessible */
    header[data-testid="stHeader"] {{
        height: 1.8rem !important;
        background: transparent !important;
    }}
    div[data-testid="stMainBlockContainer"],
    section.main .block-container {{
        padding-top: 0.85rem !important;
        padding-bottom: 1.0rem !important;
    }}
    div[data-testid="stMainBlockContainer"] h1 {{
        padding: 0 !important;
        margin: 0 0 0.15rem 0 !important;
        font-size: 1.8rem !important;
        line-height: 1.15 !important;
    }}
    div[data-testid="stMainBlockContainer"] h2,
    div[data-testid="stMainBlockContainer"] h3 {{
        padding: 0.1rem 0 !important;
        margin: 0.1rem 0 !important;
        font-size: 1.28rem !important;
    }}
    div[data-testid="stTabs"] div[role="tablist"] {{
        margin-bottom: 0.2rem !important;
    }}
    div[data-testid="stCaptionContainer"] {{
        margin-bottom: -0.15rem !important;
    }}

    /* Compact standard buttons */
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {{
        height: auto !important;
        min-height: 2.3rem !important;
        padding: 0.36rem 0.88rem !important;
        border-radius: 7px !important;
        transition: background-color 0.12s ease, border-color 0.12s ease !important;
    }}
    div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stDownloadButton"] > button div[data-testid="stMarkdownContainer"] p {{
        font-size: 0.86rem !important;
        line-height: 1.28 !important;
        margin: 0 !important;
        text-align: center !important;
    }}

    /* Sidebar spacing and portfolio size emphasis */
    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
        padding-top: 1.05rem !important;
        padding-bottom: 1.0rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{
        gap: 0.68rem !important;
    }}
    section[data-testid="stSidebar"] h1 {{
        font-size: 1.55rem !important;
        padding: 0 !important;
        margin: 0 0 0.35rem 0 !important;
        line-height: 1.25 !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stDateInput"] {{
        margin-top: 0.15rem !important;
        margin-bottom: 0.25rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stDateInput"] label {{
        margin-bottom: 0.35rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stDateInput"] input {{
        padding-top: 0.48rem !important;
        padding-bottom: 0.48rem !important;
    }}
    section[data-testid="stSidebar"] hr {{
        margin: 0.65rem 0 !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stAlert"] {{
        padding: 0 !important;
        margin: 0 !important;
        width: 100% !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stAlert"] > div {{
        width: 100% !important;
        box-sizing: border-box !important;
        padding: 0.55rem 0.72rem !important;
        margin: 0 !important;
        border-radius: 7px !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stAlert"] p {{
        font-size: 0.81rem !important;
        line-height: 1.32 !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button {{
        min-height: 2.15rem !important;
        padding: 0.32rem 0.65rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] > button p {{
        font-size: 0.82rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stMetric"] {{
        padding: 0.2rem 0 !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stMetricLabel"] p {{
        font-size: 0.85rem !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"],
    section[data-testid="stSidebar"] div[data-testid="stMetricValue"] > div {{
        font-size: 2.1rem !important;
        line-height: 1.18 !important;
    }}
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] p {{
        font-size: 0.84rem !important;
        line-height: 1.32 !important;
    }}

    /* Hide CSS marker nodes without blocking :has() selectors */
    div[data-testid="stElementContainer"]:has(.tile-marker),
    div.element-container:has(.tile-marker),
    div[data-testid="stElementContainer"]:has(.stock-matrix-anchor),
    div.element-container:has(.stock-matrix-anchor) {{
        position: absolute !important;
        width: 0 !important;
        height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        visibility: hidden !important;
        pointer-events: none !important;
    }}

    /* Tight gaps inside the 6x5 stock grid */
    div[data-testid="stVerticalBlock"]:has(.stock-matrix-anchor):not(
        :has(div[data-testid="stRadio"])
    ) {{
        gap: 0.36rem !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(.tile-marker) {{
        gap: 0.38rem !important;
    }}

    /* Flat stock cards */
    {tile_base} {{
        min-height: 60px !important;
        padding: 5px 8px !important;
        border-radius: 6px !important;
        box-shadow: none !important;
        outline: none !important;
        justify-content: flex-start !important;
        align-items: flex-start !important;
    }}
    div[data-testid="stColumn"]:has(.tile-marker)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p {{
        white-space: pre-line !important;
        text-align: left !important;
        font-size: {tile_font_rem} !important;
        line-height: {tile_line_height} !important;
        margin: 0 !important;
    }}
    div[data-testid="stColumn"]:has(.tile-marker)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em {{
        font-style: normal !important;
        font-size: {tile_sector_font_rem} !important;
        color: #94A3B8 !important;
        letter-spacing: 0.01em !important;
    }}

    /* Alternating white border */
    {white_base} {{
        background: {TILE_CARD_BG} !important;
        border: 1.25px solid {TILE_BORDER_WHITE} !important;
        border-color: {TILE_BORDER_WHITE} !important;
        color: #F1F5F9 !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    {white_hover} {{
        background: {TILE_CARD_HOVER_BG} !important;
        border: 1.25px solid {TILE_BORDER_WHITE} !important;
        border-color: {TILE_BORDER_WHITE} !important;
        color: #FFFFFF !important;
    }}

    /* Alternating light-blue border (matches Tab 1 primary line color) */
    {blue_base} {{
        background: {TILE_CARD_BG} !important;
        border: 1.25px solid {TILE_BORDER_LIGHT_BLUE} !important;
        border-color: {TILE_BORDER_LIGHT_BLUE} !important;
        color: #F1F5F9 !important;
        box-shadow: none !important;
        outline: none !important;
    }}
    {blue_hover} {{
        background: {TILE_CARD_HOVER_BG} !important;
        border: 1.25px solid {TILE_BORDER_LIGHT_BLUE} !important;
        border-color: {TILE_BORDER_LIGHT_BLUE} !important;
        color: #FFFFFF !important;
    }}

    /* Selected card (same 1.25px border prevents layout shift on click) */
    {selected_base} {{
        background: {SELECTED_CARD_BG} !important;
        border: 1.25px solid {SELECTED_CARD_ACCENT} !important;
        border-color: {SELECTED_CARD_ACCENT} !important;
        box-shadow: inset 0 0 0 0.35px {SELECTED_CARD_ACCENT} !important;
        color: #FFFFFF !important;
        outline: none !important;
    }}
    {selected_hover} {{
        background: {SELECTED_CARD_HOVER_BG} !important;
        border: 1.25px solid {SELECTED_CARD_ACCENT} !important;
        border-color: {SELECTED_CARD_ACCENT} !important;
        box-shadow: inset 0 0 0 0.35px {SELECTED_CARD_ACCENT} !important;
        color: #FFFFFF !important;
    }}
    div[data-testid="stColumn"]:has(.tile-selected)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em {{
        color: #FCA5A5 !important;
    }}

    /* Lock card typography across click states */
    div[class*="st-key-matrix_btn_"]
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stElementContainer"]:has(.tile-selected)
        + div[data-testid="stElementContainer"]
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stColumn"]:has(.tile-selected)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p {{
        font-family: {UI_MONO_FONT_STACK} !important;
        font-size: {tile_font_rem} !important;
        line-height: {tile_line_height} !important;
        text-align: left !important;
        white-space: pre-line !important;
    }}
    div[class*="st-key-matrix_btn_"]
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em,
    div[data-testid="stElementContainer"]:has(.tile-selected)
        + div[data-testid="stElementContainer"]
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em,
    div[data-testid="stColumn"]:has(.tile-selected)
        div[data-testid="stButton"] button div[data-testid="stMarkdownContainer"] p em {{
        font-family: {UI_SANS_FONT_STACK} !important;
        font-size: {tile_sector_font_rem} !important;
    }}

    /* Compact main-area KPI cards (leaves sidebar metric untouched) */
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetric"] {{
        padding: 0.08rem 0 !important;
    }}
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetricLabel"] p {{
        font-size: 0.76rem !important;
        line-height: 1.2 !important;
    }}
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetricValue"],
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetricValue"] > div {{
        font-size: 1.48rem !important;
        line-height: 1.18 !important;
    }}
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetricDelta"],
    div[data-testid="stMainBlockContainer"] div[data-testid="stMetricDelta"] > div {{
        font-size: 0.71rem !important;
    }}

    /* Equal-size benchmark preset buttons even when labels wrap */
    div[data-testid="stHorizontalBlock"]:has(
        div[class*="st-key-lifecycle_bench_"],
        div[class*="st-key-hedge_bench_"]
    ) {{
        align-items: stretch !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(
        div[class*="st-key-lifecycle_bench_"],
        div[class*="st-key-hedge_bench_"]
    ) div[data-testid="stColumn"] {{
        display: flex !important;
        flex-direction: column !important;
        min-width: 0 !important;
    }}
    div[data-testid="stHorizontalBlock"]:has(
        div[class*="st-key-lifecycle_bench_"],
        div[class*="st-key-hedge_bench_"]
    ) div[data-testid="stColumn"] :is(
        div[data-testid="stVerticalBlock"],
        div[data-testid="stElementContainer"],
        div[data-testid="stButton"]
    ) {{
        display: flex !important;
        flex-direction: column !important;
        flex: 1 1 auto !important;
        width: 100% !important;
        height: 100% !important;
    }}
    div[class*="st-key-lifecycle_bench_"] div[data-testid="stButton"] > button,
    div[class*="st-key-hedge_bench_"] div[data-testid="stButton"] > button {{
        height: 100% !important;
        min-height: 2.2rem !important;
        padding: 0.28rem 0.48rem !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
    }}
    div[class*="st-key-lifecycle_bench_"]
        div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"] p,
    div[class*="st-key-hedge_bench_"]
        div[data-testid="stButton"] > button div[data-testid="stMarkdownContainer"] p {{
        font-size: 0.76rem !important;
        line-height: 1.22 !important;
        text-align: center !important;
    }}
    </style>
    """
    st.markdown(css_block, unsafe_allow_html=True)


def toggle_stock_selection(ticker: str) -> None:
    """
    Adds or removes a ticker from session_state['selected_tickers'] (1-3 limit).

    Why: Ensures the user always has between 1 and 3 stocks selected for pricing.
    """
    current: List[str] = list(st.session_state["selected_tickers"])

    if ticker in current:
        if len(current) > MIN_UNDERLYINGS:
            current.remove(ticker)
        else:
            st.toast("Legalább 1 mögöttes részvénynek maradnia kell!")
    else:
        if len(current) < MAX_UNDERLYINGS:
            current.append(ticker)
        else:
            replaced = current[-1]
            current[-1] = ticker
            st.toast(
                f"Legfeljebb {MAX_UNDERLYINGS} részvény választható: "
                f"{replaced} lecserélve erre: {ticker}"
            )

    st.session_state["selected_tickers"] = sorted(current)


def sort_universe_snapshot(snapshot_df: pd.DataFrame, sort_mode: str) -> pd.DataFrame:
    """
    Sorts the 30-stock table by sector, volatility, or ticker symbol.

    Why: Keeps sectors in the consistent order defined by SECTOR_NAME_HU and
    sorts alphabetically by ticker inside each sector.
    """
    df_sorted = snapshot_df.copy()
    if sort_mode == SORT_BY_SECTOR:
        sector_order = {
            sector_name: idx
            for idx, sector_name in enumerate(SECTOR_NAME_HU.keys())
        }
        fallback_rank = len(sector_order)
        df_sorted["_sector_rank"] = df_sorted["sector"].map(
            lambda sec: sector_order.get(str(sec), fallback_rank)
        )
        df_sorted = df_sorted.sort_values(
            by=["_sector_rank", "sector", "ticker"],
            ascending=[True, True, True],
        ).drop(columns=["_sector_rank"])
    elif sort_mode == SORT_BY_VOL_DESC:
        df_sorted = df_sorted.sort_values(
            by=["implied_vol_pct", "ticker"],
            ascending=[False, True],
        )
    elif sort_mode == SORT_BY_TICKER_ASC:
        df_sorted = df_sorted.sort_values("ticker", ascending=True)

    return df_sorted.reset_index(drop=True)


def _resolve_tile_marker_class(
    row_idx: int,
    col_idx: int,
    is_selected: bool,
) -> str:
    """
    Assigns the card border class from grid position after sorting.

    Why: Alternating white and light-blue borders by grid coordinates keeps the
    checkerboard pattern intact regardless of the chosen sort order.
    """
    if is_selected:
        return "tile-selected"
    is_white_cell = (row_idx + col_idx) % 2 == 0
    return "tile-alt-white" if is_white_cell else "tile-alt-blue"


def render_6x5_stock_button_grid(snapshot_df: pd.DataFrame) -> None:
    """
    Displays the 30 US stocks in a compact 6x5 selectable card grid.

    Why: Lets the user compare spot price, volatility, 6-month return, and
    dividend yield across all 30 stocks at a glance before building a basket.
    """
    sort_mode = st.radio(
        label="Mátrix rendezése:",
        options=[
            SORT_BY_SECTOR,
            SORT_BY_VOL_DESC,
            SORT_BY_TICKER_ASC,
        ],
        index=0,
        horizontal=True,
    )

    df_sorted = sort_universe_snapshot(snapshot_df=snapshot_df, sort_mode=sort_mode)
    records = df_sorted.to_dict("records")
    selected_set = set(st.session_state["selected_tickers"])

    with st.container():
        st.markdown('<div class="stock-matrix-anchor"></div>', unsafe_allow_html=True)
        for row_idx in range(GRID_ROWS_COUNT):
            cols = st.columns(GRID_COLUMNS_COUNT, gap="small")
            for col_idx in range(GRID_COLUMNS_COUNT):
                flat_idx = row_idx * GRID_COLUMNS_COUNT + col_idx
                if flat_idx >= len(records):
                    continue

                item = records[flat_idx]
                ticker = str(item["ticker"])
                company = str(item["company_name"])
                sector_hu = translate_sector_name(str(item["sector"]))
                spot = float(item["spot_price"])
                vol_pct = float(item["implied_vol_pct"])
                ret_6m = float(item["trailing_6m_return_pct"])
                div_pct = float(item["dividend_yield_pct"])

                is_selected = ticker in selected_set
                card_class = _resolve_tile_marker_class(
                    row_idx=row_idx,
                    col_idx=col_idx,
                    is_selected=is_selected,
                )

                button_label = (
                    f"**{ticker}** · {company[:14]}\n"
                    f"**${spot:.2f}** | Vol.: {vol_pct:.1f}%\n"
                    f"6 hó: {ret_6m:+.1f}% | Oszt.: {div_pct:.1f}%\n"
                    f"*{sector_hu}*"
                )
                marker_html = f'<div class="tile-marker {card_class}"></div>'

                with cols[col_idx]:
                    st.markdown(marker_html, unsafe_allow_html=True)
                    if st.button(
                        label=button_label,
                        key=f"matrix_btn_{ticker}",
                        use_container_width=True,
                    ):
                        toggle_stock_selection(ticker)
                        st.rerun()


def build_barrier_preview_chart(
    norm_history_df: pd.DataFrame,
    active_tickers: Sequence[str],
    barrier_pct: float,
    brc_type: BrcType,
    autocall_pct: float,
    simulation_date_str: str,
) -> go.Figure:
    """
    Plots the past 1-year normalized stock prices against the 100% strike and barrier.

    Why: Helps judge how close the selected stocks came to the chosen barrier
    over the year leading up to issuance.
    """
    fig = go.Figure()
    color_map = build_ticker_color_map(active_tickers)
    ordered_tickers = [t for t in active_tickers if t in norm_history_df.columns]

    for ticker in ordered_tickers:
        trace_color = color_map[ticker]
        fig.add_trace(
            go.Scatter(
                x=norm_history_df.index,
                y=norm_history_df[ticker],
                mode="lines",
                name=f"{ticker} (kibocsátás = 100%)",
                line=dict(color=trace_color, width=2.2),
            )
        )

    fig.add_hline(
        y=100.0,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="Kibocsátási ár (100%)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=barrier_pct,
        line_dash="solid",
        line_color="#EF4444",
        line_width=2.3,
        annotation_text=f"Knock-in korlát ({barrier_pct:.0f}%)",
        annotation_position="bottom left",
    )
    fig.add_hrect(
        y0=0.0,
        y1=barrier_pct,
        fillcolor="#EF4444",
        opacity=0.10,
        line_width=0,
        annotation_text="Knock-in zóna",
        annotation_position="bottom right",
    )

    if brc_type in (BrcType.AUTOCALLABLE, BrcType.TRIGGER):
        fig.add_hline(
            y=autocall_pct,
            line_dash="dot",
            line_color="#10B981",
            annotation_text=f"Visszahívási küszöb ({autocall_pct:.0f}%)",
            annotation_position="top right",
        )

    fig.update_layout(
        title=build_chart_title_layout(
            f"Kiválasztott részvények 1 éves múltbeli pályája "
            f"({simulation_date_str})"
        ),
        template="plotly_dark",
        colorway=list(PREVIEW_CHART_COLORWAY),
        xaxis_title="Dátum (kibocsátást megelőző 252 kereskedési nap)",
        yaxis_title="Normalizált árfolyam (kibocsátási ár = 100%)",
        yaxis=dict(range=[max(30.0, barrier_pct - 20.0), 145.0]),
        height=415,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP, b=25),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_thetadata_smile_chart(
    theta_service: ThetaDataOptionService,
    snapshot_df: pd.DataFrame,
    active_tickers: Sequence[str],
    barrier_pct: float,
    simulation_date_str: str,
    tenor_years: float,
) -> go.Figure:
    """
    Plots the implied volatility smile (put skew) for the selected stocks.

    Why: Shows how option volatility increases toward the downside barrier
    relative to the 100% ATM strike.
    """
    fig = go.Figure()
    color_map = build_ticker_color_map(active_tickers)

    for symbol in active_tickers:
        row = snapshot_df[snapshot_df["ticker"] == symbol].iloc[0]
        spot = float(row["spot_price"])
        atm_vol = float(row["implied_vol_pct"]) / PERCENT_MULTIPLIER
        rf_rate = float(row["risk_free_rate_pct"]) / PERCENT_MULTIPLIER
        div_yield = float(row["dividend_yield_pct"]) / PERCENT_MULTIPLIER

        smile_df, _ = theta_service.build_volatility_smile_curve(
            ticker=symbol,
            trade_date_str=simulation_date_str,
            spot_price=spot,
            atm_vol=atm_vol,
            risk_free_rate=rf_rate,
            dividend_yield=div_yield,
            tenor_years=tenor_years,
        )
        trace_color = color_map[symbol]

        fig.add_trace(
            go.Scatter(
                x=smile_df["moneyness_pct"],
                y=smile_df["implied_vol_pct"],
                mode="lines+markers",
                name=f"{symbol} IV skew",
                line=dict(color=trace_color, width=2.2),
                marker=dict(color=trace_color, size=6),
                customdata=smile_df["strike"],
                hovertemplate=(
                    f"<b>{symbol}</b><br>"
                    "Moneyness: %{x:.1f}% ($%{customdata:.2f})"
                    "<br>Implikált vol.: %{y:.2f}%<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=barrier_pct,
        line_dash="solid",
        line_color="#EF4444",
        line_width=2.3,
        annotation_text=f"BRC-korlát ({barrier_pct:.0f}%)",
        annotation_position="top left",
    )
    fig.add_vline(
        x=100.0,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="Aktuális ár (100% ATM)",
        annotation_position="top right",
    )

    fig.update_layout(
        title=build_chart_title_layout("Opciós volatilitási görbe / put skew"),
        template="plotly_dark",
        colorway=list(PREVIEW_CHART_COLORWAY),
        xaxis_title="Kötési ár a jelenlegi árfolyam %-ában (moneyness)",
        yaxis_title="Implikált volatilitás (% / év)",
        height=415,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP, b=25),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Plots the 252-day return correlation heatmap for the selected basket."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        zmin=-1.0,
        zmax=1.0,
        color_continuous_scale="RdBu_r",
    )
    fig.update_layout(
        title=build_chart_title_layout("Korrelációs mátrix (252 napos)"),
        height=415,
        margin=dict(l=15, r=15, t=CHART_MARGIN_NO_LEGEND_TOP, b=25),
        coloraxis_showscale=False,
    )
    return apply_institutional_chart_style(fig)


def render_issuance_workspace(
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
    simulation_date: date,
) -> None:
    """
    Renders Tab 1: stock selection, BRC structuring controls, preview charts,
    Monte Carlo coupon pricing, and term sheet issuance.
    """
    sim_date_str = simulation_date.strftime("%Y-%m-%d")

    with st.spinner("30 amerikai részvény piaci pillanatképének betöltése..."):
        snapshot_df = get_cached_universe_snapshot(sim_date_str)

    if snapshot_df.empty:
        st.error(f"Nem található piaci adat a kiválasztott dátumra: {sim_date_str}")
        return

    st.subheader(f"1. Mögöttes részvények kiválasztása ({sim_date_str})")
    st.caption(
        "Kattints bármelyik részvénykártyára a kiválasztáshoz (**1–3 részvény**)."
    )

    render_6x5_stock_button_grid(snapshot_df=snapshot_df)

    active_tickers: List[str] = st.session_state["selected_tickers"]
    st.info(
        f"**Jelenleg kiválasztott mögöttes kosár ({len(active_tickers)} / "
        f"{MAX_UNDERLYINGS}):** "
        + "  |  ".join(
            f"**{t}** ({UNIVERSE_BY_TICKER[t].company_name})" for t in active_tickers
        )
    )

    st.divider()
    st.subheader("2. BRC-strukturálási paraméterek")

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5, ctrl_col6 = st.columns(
        [1.15, 1.0, 0.95, 0.85, 0.85, 1.05]
    )

    with ctrl_col1:
        selected_brc_type = st.selectbox(
            label="Terméktípus:",
            options=list(ISSUABLE_BRC_TYPES),
            format_func=lambda bt: ARCHETYPE_DISPLAY_LABELS[bt],
        )

    with ctrl_col2:
        barrier_pct_int = st.slider(
            label="Korlát (%):",
            min_value=MIN_BARRIER_PCT,
            max_value=MAX_BARRIER_PCT,
            value=DEFAULT_BARRIER_PCT,
            step=1,
            help="Folyamatos megfigyelésű knock-in korlát a kezdeti árfolyam %-ában.",
        )
        barrier_ratio = float(barrier_pct_int) / PERCENT_MULTIPLIER

    with ctrl_col3:
        tenor_years = st.selectbox(
            label="Futamidő:",
            options=TENOR_OPTIONS_YEARS,
            index=DEFAULT_TENOR_INDEX,
            format_func=lambda y: f"{y:g} év ({int(y * 12)} hó)".replace(".", ","),
        )
        computed_maturity_date = simulation_date + timedelta(
            days=int(tenor_years * CALENDAR_DAYS_PER_YEAR)
        )
        st.caption(f"Lejárat: **{computed_maturity_date.strftime('%Y-%m-%d')}**")

    with ctrl_col4:
        coupon_freq = st.selectbox(
            label="Kuponfizetés:",
            options=list(COUPON_FREQUENCY_LABELS.keys()),
            format_func=lambda f: COUPON_FREQUENCY_LABELS[f],
        )

    with ctrl_col5:
        nominal_usd = st.number_input(
            label="Névérték ($):",
            min_value=100.0,
            max_value=1_000_000.0,
            value=DEFAULT_NOMINAL_USD,
            step=500.0,
            format="%.0f",
        )

    with ctrl_col6:
        vol_pricing_mode = st.radio(
            label="Volatilitás:",
            options=[VOL_MODE_BARRIER_SKEW, VOL_MODE_ATM],
            index=0,
            help=(
                "Barrier skew: figyelembe veszi a nagy esések magasabb "
                "opciós árát (put skew). Aktuális ár melletti IV: a 100%-os "
                "kötési árhoz tartozó alapszintű volatilitás."
            ),
        )
        use_barrier_skew = vol_pricing_mode == VOL_MODE_BARRIER_SKEW

    autocall_pct = 100.0
    if selected_brc_type == BrcType.AUTOCALLABLE:
        autocall_pct = float(
            st.slider("Autocall visszahívási küszöb (%):", 90, 110, 100, 1)
        )

    # Fetch skew snapshots for the selected basket
    skew_snapshots: Dict[str, OptionChainSkewSnapshot] = {}
    for symbol in active_tickers:
        row = snapshot_df[snapshot_df["ticker"] == symbol].iloc[0]
        skew_snapshots[symbol] = theta_service.get_or_compute_skew_snapshot(
            ticker=symbol,
            trade_date_str=sim_date_str,
            spot_price=float(row["spot_price"]),
            fallback_atm_vol=float(row["implied_vol_pct"]) / PERCENT_MULTIPLIER,
            risk_free_rate=float(row["risk_free_rate_pct"]) / PERCENT_MULTIPLIER,
            dividend_yield=float(row["dividend_yield_pct"]) / PERCENT_MULTIPLIER,
            barrier_ratio=barrier_ratio,
            tenor_years=float(tenor_years),
        )

    norm_hist_df = catalog.extract_normalized_history(
        tickers=active_tickers,
        simulation_date=sim_date_str,
    )
    corr_df = catalog.compute_pair_correlation_matrix(
        tickers=active_tickers,
        simulation_date=sim_date_str,
    )

    vis_col1, vis_col2, vis_col3 = st.columns([1.45, 1.35, 0.80])
    with vis_col1:
        preview_fig = build_barrier_preview_chart(
            norm_history_df=norm_hist_df,
            active_tickers=active_tickers,
            barrier_pct=float(barrier_pct_int),
            brc_type=selected_brc_type,
            autocall_pct=autocall_pct,
            simulation_date_str=sim_date_str,
        )
        st.plotly_chart(preview_fig, use_container_width=True)

    with vis_col2:
        smile_fig = build_thetadata_smile_chart(
            theta_service=theta_service,
            snapshot_df=snapshot_df,
            active_tickers=active_tickers,
            barrier_pct=float(barrier_pct_int),
            simulation_date_str=sim_date_str,
            tenor_years=float(tenor_years),
        )
        st.plotly_chart(smile_fig, use_container_width=True)

    with vis_col3:
        corr_fig = build_correlation_heatmap(corr_df)
        st.plotly_chart(corr_fig, use_container_width=True)

    st.divider()
    act_col1, act_col2 = st.columns([1, 1])

    with act_col1:
        price_clicked = st.button(
            "BRC árazása és terméklap elkészítése",
            type="primary",
            use_container_width=True,
        )

    if price_clicked:
        with st.spinner("Kupon számítása Monte Carlo-szimulációval..."):
            assets_data = [catalog.load_asset_dataset(t) for t in active_tickers]
            explicit_vols = [
                (
                    skew_snapshots[t].effective_pricing_vol
                    if use_barrier_skew
                    else skew_snapshots[t].atm_implied_vol
                )
                for t in active_tickers
            ]

            generator = BrcProductGenerator(
                nominal_value=float(nominal_usd),
                simulation_count=UI_MC_SIMULATION_COUNT,
            )

            terms = generator.generate_worst_of_brc(
                assets_data=assets_data,
                issuance_date=sim_date_str,
                barrier_percent=barrier_ratio,
                tenor_years=float(tenor_years),
                coupon_frequency=coupon_freq,
                explicit_volatilities=explicit_vols,
                product_type=selected_brc_type,
                autocall_barrier_pct=autocall_pct / PERCENT_MULTIPLIER,
            )

            spots = [u.reference_level for u in terms.underlyings]
            barriers = [u.barrier_level for u in terms.underlyings]
            vols = [u.annualized_volatility for u in terms.underlyings]
            divs = [u.dividend_yield for u in terms.underlyings]
            corr_mat = corr_df.to_numpy(dtype=float)

            metrics = generator._evaluate_archetype_metrics(
                spot_prices=spots,
                barrier_levels=barriers,
                risk_free_rate=terms.risk_free_rate,
                dividend_yields=divs,
                volatilities=vols,
                correlation_matrix=corr_mat,
                tenor_years=terms.tenor_years,
                coupon_frequency=terms.coupon_frequency,
                product_type=terms.product_type,
                autocall_barrier_pct=autocall_pct / PERCENT_MULTIPLIER,
            )

            st.session_state["latest_priced_contract"] = terms
            st.session_state["latest_priced_metrics"] = metrics
            st.session_state["latest_skew_snapshots"] = skew_snapshots
            st.session_state["selected_lifecycle_isin"] = terms.isin

    priced_terms: Optional[StructuredBrcTerms] = st.session_state.get(
        "latest_priced_contract"
    )
    priced_metrics: Optional[ArchetypeValuationMetrics] = st.session_state.get(
        "latest_priced_metrics"
    )
    saved_skews: Dict[str, OptionChainSkewSnapshot] = st.session_state.get(
        "latest_skew_snapshots", {}
    )

    if priced_terms is not None and priced_metrics is not None:
        with act_col2:
            if st.button(
                "Kibocsátás és hozzáadás az aktív portfólióhoz",
                use_container_width=True,
            ):
                already_issued = any(
                    p.isin == priced_terms.isin
                    for p in st.session_state["issued_portfolio"]
                )
                if already_issued:
                    st.session_state["issuance_feedback"] = (
                        "info",
                        f"A(z) **{priced_terms.isin}** már szerepel az aktív portfólióban.",
                    )
                else:
                    st.session_state["issued_portfolio"].append(priced_terms)
                    type_label = format_product_type_alias(priced_terms.product_type)
                    st.session_state["issuance_feedback"] = (
                        "success",
                        f"A(z) **{priced_terms.isin}** ({type_label} BRC) "
                        f"bekerült a portfólióba. "
                        f"(Összesen: {len(st.session_state['issued_portfolio'])} db BRC)",
                    )
                st.rerun()

        feedback = st.session_state.pop("issuance_feedback", None)
        if feedback is not None:
            feedback_level, feedback_msg = feedback
            if feedback_level == "success":
                st.success(feedback_msg)
            else:
                st.info(feedback_msg)

        render_term_sheet_card(priced_terms, priced_metrics, saved_skews)


def render_term_sheet_card(
    terms: StructuredBrcTerms,
    metrics: ArchetypeValuationMetrics,
    skew_snapshots: Optional[Dict[str, OptionChainSkewSnapshot]] = None,
) -> None:
    """
    Displays the calibrated BRC term sheet KPIs and per-stock volatility table.

    Why: Shows the fair coupon, embedded option cost, expected duration, and
    volatility inputs in one summary block after pricing.
    """
    active_skews = skew_snapshots or {}
    st.markdown(f"#### Terméklap (term sheet) — `{terms.isin}`")

    freq_label = COUPON_FREQUENCY_LABELS.get(
        terms.coupon_frequency, terms.coupon_frequency
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Éves fix kupon",
        f"{terms.coupon_rate * PERCENT_MULTIPLIER:.2f}%",
        delta=freq_label,
    )
    m2.metric(
        "Beágyazott DIP-opció értéke",
        f"{metrics.surviving_dip_pv_pct * PERCENT_MULTIPLIER:.2f}%",
        delta=f"-${metrics.surviving_dip_pv_pct * terms.nominal_value:.2f} névértékre",
        delta_color="inverse",
        help="A befektető által eladott Down-and-In Put opció jelenértéke; ebből finanszírozható a magas kupon.",
    )
    m3.metric(
        "Korai visszahívás esélye",
        f"{metrics.early_redemption_prob * PERCENT_MULTIPLIER:.1f}%",
    )
    m4.metric(
        "Várható futamidő",
        f"{metrics.expected_duration_years:.2f} év",
        delta=f"Max.: {terms.tenor_years:.2f} év",
    )
    m5.metric(
        "Kockázatmentes kamat (USD)",
        f"{terms.risk_free_rate * PERCENT_MULTIPLIER:.2f}%",
    )

    underlyings_rows = []
    for u in terms.underlyings:
        sk = active_skews.get(u.ticker)
        atm_str = (
            f"{sk.atm_implied_vol * PERCENT_MULTIPLIER:.2f}%"
            if sk
            else f"{u.annualized_volatility * PERCENT_MULTIPLIER:.2f}%"
        )
        bar_iv_str = (
            f"{sk.barrier_put_implied_vol * PERCENT_MULTIPLIER:.2f}%" if sk else "-"
        )
        vanna_str = f"{sk.barrier_vanna:+.4f}" if sk else "-"
        src_str = sk.source if sk else "VRP proxy"

        iv_12m_str = f"{sk.iv_12m_atm * PERCENT_MULTIPLIER:.2f}%" if sk else "-"
        iv_18m_str = f"{sk.iv_18m_atm * PERCENT_MULTIPLIER:.2f}%" if sk else "-"
        iv_24m_str = f"{sk.iv_24m_atm * PERCENT_MULTIPLIER:.2f}%" if sk else "-"

        underlyings_rows.append(
            {
                "Részvény": u.ticker,
                "Kezdeti ár (100%)": f"${u.strike_price:.2f}",
                f"Korlát ({u.barrier_percent * PERCENT_MULTIPLIER:.0f}%)": (
                    f"${u.barrier_level:.2f}"
                ),
                "12 havi IV": iv_12m_str,
                "18 havi IV": iv_18m_str,
                "24 havi IV": iv_24m_str,
                f"Illesztett ATM IV ({_fmt_hu_decimal(terms.tenor_years)} év)": atm_str,
                "Korlátközeli IV": bar_iv_str,
                "Használt árazási IV": (
                    f"{u.annualized_volatility * PERCENT_MULTIPLIER:.2f}%"
                ),
                "Vanna": vanna_str,
                "Adatforrás": src_str,
            }
        )

    st.dataframe(
        pd.DataFrame(underlyings_rows), use_container_width=True, hide_index=True
    )


@dataclass(frozen=True)
class PortfolioPositionSnapshot:
    """
    Stores one BRC's mark-to-market value, dollar Greeks, and peak exposure.

    Why: Tracks both current-day and historical peak hedge requirements so
    Tab 4 tables and charts stay informative even near final maturity.
    """

    isin: str
    product_type_label: str
    basket_label: str
    worst_of_ticker: str
    sector_label: str
    fixing_date: date
    maturity_date: date
    eval_date: date
    nominal_usd: float
    is_active_on_date: bool
    coupon_rate_pct: float
    barrier_pct: float
    worst_of_perf_pct: float
    barrier_buffer_pct: float
    dirty_mtm_usd: float
    dip_liability_usd: float
    coupons_paid_usd: float
    dollar_delta_usd: float
    peak_dollar_delta_usd: float
    dollar_gamma_usd: float
    dollar_vega_usd: float
    dollar_theta_usd: float
    dollar_vanna_usd: float
    hedge_shares_worst_of: float
    peak_hedge_shares_worst_of: float
    status_label: str


@dataclass(frozen=True)
class PortfolioStrategyAggregate:
    """Holds portfolio-wide hedging metrics for one strategy up to a cutoff date."""

    strategy_name: str
    total_terminal_pnl_usd: float
    total_terminal_pnl_pct: float
    combined_pnl_volatility_usd: float
    portfolio_max_drawdown_usd: float
    total_transaction_costs_usd: float
    total_shares_traded: float
    per_brc_terminal_pnl: Dict[str, float]


def get_cached_contract_lifecycle(
    contract: StructuredBrcTerms,
    catalog: UniverseCatalogService,
) -> LifecycleEvaluationResult:
    """Computes and caches the daily lifecycle path for a BRC contract."""
    lifecycle_cache = st.session_state.setdefault("portfolio_lifecycle_cache", {})
    cache_key = f"{contract.isin}_v2"
    if cache_key in lifecycle_cache:
        return lifecycle_cache[cache_key]

    assets_data = [
        catalog.load_asset_dataset(u.ticker) for u in contract.underlyings
    ]
    analyzer = BrcLifecycleAnalyzer(nominal_value=contract.nominal_value)
    res = analyzer.evaluate_contract_lifecycle(
        contract=contract,
        assets_data=assets_data,
        valuation_end_date=contract.final_fixing_date,
    )
    lifecycle_cache[cache_key] = res
    return res


def evaluate_single_position_at_target(
    contract: StructuredBrcTerms,
    full_lifecycle: LifecycleEvaluationResult,
    valuation_mode: str,
    target_portfolio_date: date,
) -> PortfolioPositionSnapshot:
    """
    Evaluates one BRC position at the chosen date or peak-stress mode.

    Why: Computes active dollar Greeks on the inspected day alongside the
    highest hedge exposure reached up to that date.
    """
    df_hist = full_lifecycle.history_df
    nom = contract.nominal_value
    first_u = contract.underlyings[0]
    barrier_ratio = first_u.barrier_percent
    barrier_pct = barrier_ratio * PERCENT_MULTIPLIER
    basket_str = " / ".join(u.ticker for u in contract.underlyings)
    default_sector = UNIVERSE_BY_TICKER.get(
        first_u.ticker, UNIVERSE_BY_TICKER["AAPL"]
    ).sector

    if valuation_mode == "peak_stress":
        row_idx = int(df_hist["dip_value_pct"].idxmax()) if len(df_hist) > 1 else 0
        row = df_hist.iloc[row_idx]
        eligible_df = df_hist.iloc[: row_idx + 1]
        eval_dt = row["date"]
    else:
        eval_dt = min(target_portfolio_date, contract.final_fixing_date)
        if target_portfolio_date < contract.initial_fixing_date:
            return PortfolioPositionSnapshot(
                isin=contract.isin,
                product_type_label=format_product_type_alias(contract.product_type),
                basket_label=basket_str,
                worst_of_ticker=first_u.ticker,
                sector_label=default_sector,
                fixing_date=contract.initial_fixing_date,
                maturity_date=contract.final_fixing_date,
                eval_date=target_portfolio_date,
                nominal_usd=nom,
                is_active_on_date=False,
                coupon_rate_pct=contract.coupon_rate * PERCENT_MULTIPLIER,
                barrier_pct=barrier_pct,
                worst_of_perf_pct=100.0,
                barrier_buffer_pct=100.0 - barrier_pct,
                dirty_mtm_usd=0.0,
                dip_liability_usd=0.0,
                coupons_paid_usd=0.0,
                dollar_delta_usd=0.0,
                peak_dollar_delta_usd=0.0,
                dollar_gamma_usd=0.0,
                dollar_vega_usd=0.0,
                dollar_theta_usd=0.0,
                dollar_vanna_usd=0.0,
                hedge_shares_worst_of=0.0,
                peak_hedge_shares_worst_of=0.0,
                status_label=(
                    f"{PENDING_ISSUANCE_LABEL_PREFIX} ({contract.initial_fixing_date})"
                ),
            )

        eligible_df = df_hist.loc[df_hist["date"] <= eval_dt]
        if eligible_df.empty:
            eligible_df = df_hist.iloc[:1]
        row = eligible_df.iloc[-1]

    worst_tkr = str(row["worst_of_ticker"])
    worst_u = next(
        (u for u in contract.underlyings if u.ticker == worst_tkr),
        first_u,
    )
    sector_name = UNIVERSE_BY_TICKER.get(
        worst_tkr, UNIVERSE_BY_TICKER["AAPL"]
    ).sector
    worst_perf_pct = float(row["worst_of_perf_pct"])
    worst_perf_ratio = worst_perf_pct / PERCENT_MULTIPLIER
    current_worst_spot = max(
        MIN_SPOT_FLOOR, worst_u.reference_level * worst_perf_ratio
    )
    buffer_pct = float(row["barrier_distance_pct"])

    is_called = bool(row["is_called_early"])
    is_knocked = bool(row["is_knocked_in"])
    paid_coupons_usd = (float(row["paid_coupons_pct"]) / PERCENT_MULTIPLIER) * nom

    peak_abs_delta = float(eligible_df["dip_delta"].abs().max())
    peak_dollar_delta = peak_abs_delta * nom
    peak_hedge_sh = peak_dollar_delta / max(MIN_SPOT_FLOOR, worst_u.reference_level)

    last_hist_date = row["date"]
    at_final_maturity = (
        valuation_mode == HORIZON_FINAL_MATURITY
        or target_portfolio_date >= contract.final_fixing_date
        or (eval_dt == last_hist_date and eval_dt >= contract.final_fixing_date)
    )

    if valuation_mode != "peak_stress" and at_final_maturity:
        if is_called:
            status_str = CALLED_STATUS_LABEL
            dip_usd = 0.0
        elif is_knocked:
            status_str = MATURED_KNOCKED_STATUS_LABEL
            dip_usd = max(0.0, 1.0 - worst_perf_ratio) * nom
        else:
            status_str = MATURED_PAR_STATUS_LABEL
            dip_usd = 0.0

        mtm_usd = max(0.0, nom - dip_usd)
        return PortfolioPositionSnapshot(
            isin=contract.isin,
            product_type_label=format_product_type_alias(contract.product_type),
            basket_label=basket_str,
            worst_of_ticker=worst_tkr,
            sector_label=sector_name,
            fixing_date=contract.initial_fixing_date,
            maturity_date=contract.final_fixing_date,
            eval_date=last_hist_date,
            nominal_usd=nom,
            is_active_on_date=True,
            coupon_rate_pct=contract.coupon_rate * PERCENT_MULTIPLIER,
            barrier_pct=barrier_pct,
            worst_of_perf_pct=worst_perf_pct,
            barrier_buffer_pct=buffer_pct,
            dirty_mtm_usd=mtm_usd,
            dip_liability_usd=dip_usd,
            coupons_paid_usd=paid_coupons_usd,
            dollar_delta_usd=0.0,
            peak_dollar_delta_usd=peak_dollar_delta,
            dollar_gamma_usd=0.0,
            dollar_vega_usd=0.0,
            dollar_theta_usd=0.0,
            dollar_vanna_usd=0.0,
            hedge_shares_worst_of=0.0,
            peak_hedge_shares_worst_of=peak_hedge_sh,
            status_label=status_str,
        )

    dip_usd = (float(row["dip_value_pct"]) / PERCENT_MULTIPLIER) * nom
    mtm_usd = max(0.0, nom - dip_usd)
    dip_delta = _clean_signed_zero(float(row["dip_delta"]))
    dip_gamma = _clean_signed_zero(float(row["dip_gamma"]))
    dip_vega = _clean_signed_zero(float(row["dip_vega"]))
    dip_theta = _clean_signed_zero(float(row["dip_theta"]))
    dip_vanna = _clean_signed_zero(float(row["dip_vanna"]))

    dollar_delta = dip_delta * nom
    dollar_gamma = dip_gamma * nom * GAMMA_VANNA_PCT_SCALE
    dollar_vega = (dip_vega / PERCENT_MULTIPLIER) * nom
    dollar_theta = (dip_theta / PERCENT_MULTIPLIER) * nom
    dollar_vanna = dip_vanna * nom * GAMMA_VANNA_PCT_SCALE
    hedge_sh = abs(dollar_delta) / current_worst_spot if not is_called else 0.0

    if is_called:
        status_str = CALLED_STATUS_LABEL
    elif is_knocked:
        status_str = KNOCKED_IN_STATUS_LABEL
    else:
        status_str = ACTIVE_STATUS_LABEL

    return PortfolioPositionSnapshot(
        isin=contract.isin,
        product_type_label=format_product_type_alias(contract.product_type),
        basket_label=basket_str,
        worst_of_ticker=worst_tkr,
        sector_label=sector_name,
        fixing_date=contract.initial_fixing_date,
        maturity_date=contract.final_fixing_date,
        eval_date=last_hist_date,
        nominal_usd=nom,
        is_active_on_date=True,
        coupon_rate_pct=contract.coupon_rate * PERCENT_MULTIPLIER,
        barrier_pct=barrier_pct,
        worst_of_perf_pct=worst_perf_pct,
        barrier_buffer_pct=buffer_pct,
        dirty_mtm_usd=mtm_usd,
        dip_liability_usd=dip_usd,
        coupons_paid_usd=paid_coupons_usd,
        dollar_delta_usd=dollar_delta,
        peak_dollar_delta_usd=peak_dollar_delta,
        dollar_gamma_usd=dollar_gamma,
        dollar_vega_usd=dollar_vega,
        dollar_theta_usd=dollar_theta,
        dollar_vanna_usd=dollar_vanna,
        hedge_shares_worst_of=hedge_sh,
        peak_hedge_shares_worst_of=peak_hedge_sh,
        status_label=status_str,
    )


def evaluate_portfolio_book_positions(
    portfolio: Sequence[StructuredBrcTerms],
    catalog: UniverseCatalogService,
    valuation_mode: str,
    target_portfolio_date: date,
) -> List[PortfolioPositionSnapshot]:
    """Evaluates every BRC contract in the book at the chosen mode and date."""
    snapshots: List[PortfolioPositionSnapshot] = []
    for contract in portfolio:
        try:
            full_lc = get_cached_contract_lifecycle(contract, catalog)
            snap = evaluate_single_position_at_target(
                contract=contract,
                full_lifecycle=full_lc,
                valuation_mode=valuation_mode,
                target_portfolio_date=target_portfolio_date,
            )
            snapshots.append(snap)
        except Exception as exc:
            logger.warning(
                "Could not evaluate portfolio position %s: %s",
                contract.isin,
                exc,
            )
    return snapshots


def aggregate_portfolio_hedging_strategies(
    portfolio: Sequence[StructuredBrcTerms],
    snapshots: Sequence[PortfolioPositionSnapshot],
    catalog: UniverseCatalogService,
    valuation_mode: str,
    target_portfolio_date: date,
    transaction_cost_bps: float = DEFAULT_PORTFOLIO_TC_BPS,
    alpha_scale: float = DEFAULT_PORTFOLIO_ALPHA_SCALE,
    beta_scale: float = DEFAULT_PORTFOLIO_BETA_SCALE,
    use_rich_signals: bool = False,
) -> Tuple[Dict[str, PortfolioStrategyAggregate], pd.DataFrame]:
    """
    Aggregates all 5 hedging strategies across the portfolio up to target_portfolio_date.

    Why: Aligns contracts with different fixing and maturity dates onto a single
    calendar so cumulative portfolio PnL and drawdowns are summed accurately.
    """
    strategy_order = [
        STRATEGY_UNHEDGED_LABEL,
        STRATEGY_BS_LABEL,
        STRATEGY_FINGPT_CONS_LABEL,
        STRATEGY_FINGPT_BAL_LABEL,
        STRATEGY_FINGPT_AGG_LABEL,
    ]
    snap_by_isin = {s.isin: s for s in snapshots}
    per_contract_suites: Dict[str, Dict[str, HedgingBacktestSummary]] = {}

    for contract in portfolio:
        assets_data = [
            catalog.load_asset_dataset(u.ticker) for u in contract.underlyings
        ]
        suite = run_five_strategy_hedging_suite(
            contract=contract,
            assets_data=assets_data,
            transaction_cost_bps=transaction_cost_bps,
            alpha_scale=alpha_scale,
            beta_scale=beta_scale,
            valuation_end_date=contract.final_fixing_date,
            use_rich_signals=use_rich_signals,
        )
        per_contract_suites[contract.isin] = suite

    if valuation_mode == "peak_stress":
        max_cutoff_str = max(s.eval_date.strftime("%Y-%m-%d") for s in snapshots)
    else:
        max_cutoff_str = target_portfolio_date.strftime("%Y-%m-%d")

    all_dates_set = set()
    for suite in per_contract_suites.values():
        for rec in suite[STRATEGY_BS_LABEL].daily_records:
            if rec.date <= max_cutoff_str:
                all_dates_set.add(rec.date)

    if not all_dates_set:
        first_suite = next(iter(per_contract_suites.values()))
        all_dates_set.add(first_suite[STRATEGY_BS_LABEL].daily_records[0].date)

    sorted_dates = sorted(all_dates_set)
    timeline_df = pd.DataFrame({"date": sorted_dates})
    active_nominal = sum(
        s.nominal_usd for s in snapshots if s.is_active_on_date
    ) or sum(c.nominal_value for c in portfolio)

    aggregates: Dict[str, PortfolioStrategyAggregate] = {}

    for strat_label in strategy_order:
        combined_cum_pnl = np.zeros(len(sorted_dates), dtype=float)
        total_tc = 0.0
        total_shares = 0.0
        per_brc_pnl: Dict[str, float] = {}

        for contract in portfolio:
            snap = snap_by_isin.get(contract.isin)
            if snap is not None and not snap.is_active_on_date:
                per_brc_pnl[contract.isin] = 0.0
                continue

            contract_cutoff_str = (
                snap.eval_date.strftime("%Y-%m-%d")
                if snap is not None
                else max_cutoff_str
            )
            full_summary = per_contract_suites[contract.isin][strat_label]
            sliced_records = [
                r
                for r in full_summary.daily_records
                if r.date <= contract_cutoff_str
            ]
            if not sliced_records:
                per_brc_pnl[contract.isin] = 0.0
                continue

            total_tc += sum(r.transaction_cost_usd for r in sliced_records)
            total_shares += sum(abs(r.traded_shares) for r in sliced_records)
            per_brc_pnl[contract.isin] = float(
                sliced_records[-1].net_hedging_pnl_usd
            )

            c_series = pd.Series(
                data=[r.net_hedging_pnl_usd for r in sliced_records],
                index=[r.date for r in sliced_records],
                dtype=float,
            )
            aligned_s = c_series.reindex(sorted_dates)
            first_valid = aligned_s.first_valid_index()
            if first_valid is not None:
                aligned_s.loc[:first_valid] = aligned_s.loc[:first_valid].fillna(0.0)
            aligned_s = aligned_s.ffill().fillna(0.0)
            combined_cum_pnl += aligned_s.to_numpy(dtype=float)

        timeline_df[strat_label] = np.round(combined_cum_pnl, 2)

        pnl_diffs = (
            np.diff(combined_cum_pnl)
            if len(combined_cum_pnl) > 1
            else np.array([0.0])
        )
        comb_vol = float(np.std(pnl_diffs) * np.sqrt(float(TRADING_DAYS_PER_YEAR)))
        running_peak = np.maximum.accumulate(combined_cum_pnl)
        port_max_dd = (
            float(np.min(combined_cum_pnl - running_peak))
            if len(combined_cum_pnl) > 0
            else 0.0
        )
        term_pnl_usd = float(sum(per_brc_pnl.values()))
        term_pnl_pct = (
            term_pnl_usd / max(1.0, active_nominal)
        ) * PERCENT_MULTIPLIER

        aggregates[strat_label] = PortfolioStrategyAggregate(
            strategy_name=strat_label,
            total_terminal_pnl_usd=round(term_pnl_usd, 2),
            total_terminal_pnl_pct=round(term_pnl_pct, 2),
            combined_pnl_volatility_usd=round(comb_vol, 2),
            portfolio_max_drawdown_usd=round(port_max_dd, 2),
            total_transaction_costs_usd=round(total_tc, 2),
            total_shares_traded=round(total_shares, 2),
            per_brc_terminal_pnl=per_brc_pnl,
        )

    return aggregates, timeline_df


def build_portfolio_cumulative_pnl_chart(
    timeline_df: pd.DataFrame,
    num_active: int,
    active_nominal_usd: float,
    cutoff_label: str,
) -> go.Figure:
    """Plots combined portfolio-wide cumulative hedging PnL across the 5 strategies."""
    fig = go.Figure()

    for label, color_hex in HEDGING_STRATEGY_COLORS.items():
        if label not in timeline_df.columns:
            continue
        is_main = label in (STRATEGY_BS_LABEL, STRATEGY_FINGPT_BAL_LABEL)
        fig.add_trace(
            go.Scatter(
                x=timeline_df["date"],
                y=timeline_df[label],
                mode="lines",
                name=label,
                line=dict(
                    color=color_hex,
                    width=3.2 if is_main else 1.9,
                    dash="dot" if label == STRATEGY_UNHEDGED_LABEL else "solid",
                ),
            )
        )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="$0.00 portfólió replikációs egyensúly",
        annotation_position="bottom left",
    )

    fig.update_layout(
        title=build_chart_title_layout(
            f"Kumulált nettó fedezési PnL ({cutoff_label}) — "
            f"{num_active} aktív BRC (${active_nominal_usd:,.0f})"
        ),
        template="plotly_dark",
        height=460,
        margin=dict(l=20, r=20, t=CHART_MARGIN_MULTI_LEGEND_TOP, b=25),
        xaxis_title="Kereskedési nap",
        yaxis_title="Portfólió aggregált nettó fedezési PnL ($ USD)",
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_per_brc_strategy_bar_chart(
    aggregates: Dict[str, PortfolioStrategyAggregate],
    portfolio: Sequence[StructuredBrcTerms],
) -> go.Figure:
    """
    Plots per-BRC hedging PnL grouped by strategy on the inspected date.

    Why: Uses compact multi-line x-axis labels and shortened legend titles so
    individual contract bars remain easy to read.
    """
    fig = go.Figure()

    seen_counts: Dict[str, int] = {}
    compact_labels: List[str] = []
    for contract in portfolio:
        base_lbl = build_compact_brc_axis_label(contract)
        count = seen_counts.get(base_lbl, 0)
        seen_counts[base_lbl] = count + 1
        compact_labels.append(
            build_compact_brc_axis_label(contract, occurrence_idx=count)
        )

    isin_customdata = [contract.isin for contract in portfolio]
    show_bar_text = len(portfolio) <= PER_BRC_BAR_MAX_TEXT_COUNT
    all_y_vals: List[float] = []

    for strat_label in (
        STRATEGY_BS_LABEL,
        STRATEGY_FINGPT_CONS_LABEL,
        STRATEGY_FINGPT_BAL_LABEL,
        STRATEGY_FINGPT_AGG_LABEL,
    ):
        agg = aggregates[strat_label]
        short_name = shorten_strategy_legend_label(strat_label)
        y_vals = [
            agg.per_brc_terminal_pnl.get(c.isin, ZERO_BASELINE)
            for c in portfolio
        ]
        all_y_vals.extend(y_vals)

        fig.add_trace(
            go.Bar(
                x=compact_labels,
                y=y_vals,
                name=short_name,
                marker_color=HEDGING_STRATEGY_COLORS.get(strat_label, "#FFFFFF"),
                customdata=isin_customdata,
                text=[f"{v:+.1f}" for v in y_vals] if show_bar_text else None,
                textposition="outside" if show_bar_text else "none",
                textfont=dict(size=PER_BRC_BAR_TEXT_FONT_SIZE, color="#E2E8F0"),
                cliponaxis=False,
                hovertemplate=(
                    f"<b>{short_name}</b><br>"
                    "ISIN: %{customdata}<br>"
                    "Nettó PnL: $%{y:+.2f}<extra></extra>"
                ),
            )
        )

    max_val = max(all_y_vals + [ZERO_BASELINE])
    min_val = min(all_y_vals + [ZERO_BASELINE])
    span = max(max_val - min_val, PER_BRC_MIN_Y_PADDING)
    y_pad = max(span * PER_BRC_Y_PADDING_RATIO, PER_BRC_MIN_Y_PADDING)

    fig.add_hline(y=ZERO_BASELINE, line_color="#64748B", line_width=1.0)
    fig.update_layout(
        title=build_chart_title_layout(
            "BRC-nkénti nettó fedezési PnL ($ USD) a kiválasztott napon"
        ),
        template="plotly_dark",
        barmode="group",
        bargap=PER_BRC_BAR_GAP,
        bargroupgap=PER_BRC_BAR_GROUP_GAP,
        height=PER_BRC_BAR_CHART_HEIGHT,
        margin=dict(
            l=20,
            r=20,
            t=PER_BRC_BAR_TOP_MARGIN,
            b=PER_BRC_BAR_BOTTOM_MARGIN,
        ),
        xaxis=dict(
            title=dict(
                text="Kibocsátott BRC-struktúra",
                standoff=PER_BRC_AXIS_TITLE_STANDOFF,
            ),
            tickangle=(
                0
                if len(portfolio) <= PER_BRC_BAR_MAX_TEXT_COUNT
                else PER_BRC_TILT_ANGLE_LARGE_BOOK
            ),
            tickfont=dict(size=PER_BRC_AXIS_TICK_FONT_SIZE),
            automargin=True,
        ),
        yaxis=dict(
            title="Nettó fedezési PnL ($ USD)",
            range=[min_val - y_pad, max_val + y_pad],
        ),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def aggregate_underlying_exposures(
    snapshots: Sequence[PortfolioPositionSnapshot],
) -> pd.DataFrame:
    """Sums active and peak hedge exposures and dollar Greeks by worst-of stock."""
    grouped: Dict[str, Dict[str, object]] = {}

    for snap in snapshots:
        if not snap.is_active_on_date:
            continue
        tkr = snap.worst_of_ticker
        if tkr not in grouped:
            meta = UNIVERSE_BY_TICKER.get(tkr, UNIVERSE_BY_TICKER["AAPL"])
            grouped[tkr] = {
                COL_TICKER: tkr,
                COL_COMPANY: meta.company_name,
                COL_SECTOR: translate_sector_name(meta.sector),
                COL_ACTIVE_COUNT: 0,
                COL_ACTIVE_NOMINAL: 0.0,
                COL_UNHEDGED_DIP: 0.0,
                COL_CURR_HEDGE: 0.0,
                COL_PEAK_HEDGE: 0.0,
                COL_NET_GAMMA: 0.0,
                COL_NET_VEGA: 0.0,
                COL_CURR_SHARES: 0.0,
                COL_PEAK_SHARES: 0.0,
            }

        entry = grouped[tkr]
        entry[COL_ACTIVE_COUNT] = int(entry[COL_ACTIVE_COUNT]) + 1
        entry[COL_ACTIVE_NOMINAL] = float(entry[COL_ACTIVE_NOMINAL]) + snap.nominal_usd
        entry[COL_UNHEDGED_DIP] = (
            float(entry[COL_UNHEDGED_DIP]) + snap.dip_liability_usd
        )
        entry[COL_CURR_HEDGE] = float(entry[COL_CURR_HEDGE]) + abs(
            snap.dollar_delta_usd
        )
        entry[COL_PEAK_HEDGE] = float(entry[COL_PEAK_HEDGE]) + abs(
            snap.peak_dollar_delta_usd
        )
        entry[COL_NET_GAMMA] = float(entry[COL_NET_GAMMA]) + snap.dollar_gamma_usd
        entry[COL_NET_VEGA] = float(entry[COL_NET_VEGA]) + snap.dollar_vega_usd
        entry[COL_CURR_SHARES] = (
            float(entry[COL_CURR_SHARES]) + snap.hedge_shares_worst_of
        )
        entry[COL_PEAK_SHARES] = (
            float(entry[COL_PEAK_SHARES]) + snap.peak_hedge_shares_worst_of
        )

    df_agg = pd.DataFrame(list(grouped.values()))
    if df_agg.empty:
        return df_agg

    return df_agg.sort_values(by=COL_PEAK_HEDGE, ascending=False).reset_index(
        drop=True
    )


def build_ticker_exposure_chart(agg_df: pd.DataFrame) -> go.Figure:
    """
    Plots current hedge notional, historical peak hedge notional, and DIP exposure.

    Why: Showing peak notional alongside current delta keeps the chart useful
    even on calm dates or at maturity when current delta approaches zero.
    """
    fig = go.Figure()

    if not agg_df.empty:
        fig.add_trace(
            go.Bar(
                x=agg_df[COL_TICKER],
                y=agg_df[COL_CURR_HEDGE],
                name="Aktuális fedezeti igény ($ |Δ|)",
                marker_color="#38BDF8",
                text=[f"${v:,.1f}" for v in agg_df[COL_CURR_HEDGE]],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                x=agg_df[COL_TICKER],
                y=agg_df[COL_PEAK_HEDGE],
                name="Eddigi csúcsfedezet (max. $ |Δ|)",
                marker_color="#6366F1",
                opacity=0.65,
                text=[f"Max.: ${v:,.0f}" for v in agg_df[COL_PEAK_HEDGE]],
                textposition="auto",
            )
        )
        fig.add_trace(
            go.Bar(
                x=agg_df[COL_TICKER],
                y=agg_df[COL_UNHEDGED_DIP],
                name="Beágyazott DIP-opció ($)",
                marker_color="#FFFFFF",
                text=[f"${v:,.1f}" for v in agg_df[COL_UNHEDGED_DIP]],
                textposition="auto",
                insidetextfont=dict(color="#0F172A"),
                outsidetextfont=dict(color="#E2E8F0"),
            )
        )

    fig.update_layout(
        title=build_chart_title_layout(
            "Részvényenkénti fedezeti igény és opciós kitettség ($)"
        ),
        template="plotly_dark",
        barmode="group",
        height=405,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP, b=25),
        xaxis_title="Leggyengébb (worst-of) mögöttes részvény",
        yaxis_title="Dollárérték ($ USD)",
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_barrier_buffer_chart(
    snapshots: Sequence[PortfolioPositionSnapshot],
) -> go.Figure:
    """Plots each BRC's current distance to its knock-in barrier as horizontal bars."""
    sorted_snaps = sorted(snapshots, key=lambda s: s.barrier_buffer_pct)
    labels = [f"{s.isin} ({s.worst_of_ticker})" for s in sorted_snaps]
    buffers = [
        s.barrier_buffer_pct if s.is_active_on_date else 0.0 for s in sorted_snaps
    ]
    colors = [
        "#64748B"
        if not s.is_active_on_date
        else (
            "#EF4444"
            if s.barrier_buffer_pct <= 0.0
            else ("#F59E0B" if s.barrier_buffer_pct < 20.0 else "#10B981")
        )
        for s in sorted_snaps
    ]
    texts = [
        "Nem kibocsátott"
        if not s.is_active_on_date
        else f"{s.barrier_buffer_pct:+.1f}% ({s.eval_date})"
        for s in sorted_snaps
    ]

    fig = go.Figure(
        go.Bar(
            x=buffers,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="auto",
        )
    )
    fig.add_vline(
        x=0.0,
        line_dash="solid",
        line_color="#EF4444",
        line_width=2,
        annotation_text="Knock-in határ (0%)",
    )

    fig.update_layout(
        title=build_chart_title_layout(
            "Pozíciók távolsága a knock-in korláttól (korlátpuffer, %)"
        ),
        template="plotly_dark",
        height=405,
        margin=dict(l=20, r=20, t=CHART_MARGIN_NO_LEGEND_TOP, b=25),
        xaxis_title="Távolság a korláttól (%-pont)",
        yaxis_title="BRC ISIN (worst-of)",
    )
    return apply_institutional_chart_style(fig)


def _load_or_create_benchmark_contract(
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
    tickers: Sequence[str],
    fixing_date_str: str,
    barrier_ratio: float,
    tenor_years: float,
    product_type: BrcType,
) -> StructuredBrcTerms:
    """Calibrates and returns one of the built-in benchmark BRC contracts."""
    assets_list = [catalog.load_asset_dataset(t) for t in tickers]
    explicit_vols: List[float] = []
    for asset_data in assets_list:
        row_s = asset_data.prices.loc[
            asset_data.prices.index <= pd.Timestamp(fixing_date_str)
        ].iloc[-1]
        snap = theta_service.get_or_compute_skew_snapshot(
            ticker=asset_data.ticker,
            trade_date_str=fixing_date_str,
            spot_price=float(row_s["Close"]),
            fallback_atm_vol=float(
                row_s.get("proxy_implied_volatility", DEFAULT_FALLBACK_VOL)
            ),
            risk_free_rate=float(
                row_s.get("risk_free_rate", DEFAULT_FALLBACK_RF_RATE)
            ),
            dividend_yield=asset_data.dividend_yield,
            barrier_ratio=barrier_ratio,
            tenor_years=tenor_years,
        )
        explicit_vols.append(snap.effective_pricing_vol)

    generator = BrcProductGenerator(
        nominal_value=DEFAULT_NOMINAL_USD,
        simulation_count=UI_MC_SIMULATION_COUNT,
    )
    return generator.generate_worst_of_brc(
        assets_data=assets_list,
        issuance_date=fixing_date_str,
        barrier_percent=barrier_ratio,
        tenor_years=tenor_years,
        explicit_volatilities=explicit_vols,
        product_type=product_type,
    )


def render_portfolio_overview_tab(
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
) -> None:
    """
    Renders Tab 4: portfolio-wide valuation, per-stock risk netting, and
    aggregated 5-strategy hedging results up to the selected trading day.
    """
    st.markdown("### 4. Portfóliókönyv és összesített fedezési mérleg")

    portfolio = _get_active_portfolio_contracts()

    act_c1, act_c2 = st.columns([2.8, 1.2])
    with act_c1:
        if st.button(
            "Mind a 4 mintaszerződés betöltése a portfóliókönyvbe",
            type="primary",
            use_container_width=True,
        ):
            with st.spinner(
                "4 mintaszerződése kalibrálása és betöltése..."
            ):
                for _, tkrs, fix_dt, bar_r, ten_y, p_type in BENCHMARK_PRESETS:
                    already_exists = any(
                        [u.ticker for u in p.underlyings] == tkrs
                        and str(p.initial_fixing_date) == fix_dt
                        and p.product_type == p_type
                        for p in st.session_state["issued_portfolio"]
                    )
                    if already_exists:
                        continue

                    brc_contract = _load_or_create_benchmark_contract(
                        catalog=catalog,
                        theta_service=theta_service,
                        tickers=tkrs,
                        fixing_date_str=fix_dt,
                        barrier_ratio=bar_r,
                        tenor_years=ten_y,
                        product_type=p_type,
                    )
                    st.session_state["issued_portfolio"].append(brc_contract)
                    st.session_state["latest_priced_contract"] = brc_contract
                    st.session_state["selected_lifecycle_isin"] = brc_contract.isin
            st.rerun()

    with act_c2:
        if st.button("Portfóliókönyv ürítése", use_container_width=True):
            st.session_state["issued_portfolio"] = []
            st.session_state["latest_priced_contract"] = None
            st.rerun()

    if not portfolio:
        st.info(
            "A portfóliókönyv jelenleg üres. Kattints a fenti **Mind a 4 intézményi "
            "benchmark betöltése a portfóliókönyvbe** gombra, vagy bocsáss ki "
            "struktúrákat az **1. fülön**!"
        )
        return

    trading_dates_set = set()
    for c in portfolio:
        lc_res = get_cached_contract_lifecycle(c, catalog)
        for d_val in lc_res.history_df["date"].tolist():
            trading_dates_set.add(d_val)

    sorted_trading_dates = sorted(trading_dates_set)
    first_issuance_date = sorted_trading_dates[0]
    last_maturity_date = sorted_trading_dates[-1]

    valuation_mode = st.radio(
        label="Portfólió nézet / értékelési időpont:",
        options=[HORIZON_DATE_SLIDER, "peak_stress", HORIZON_FINAL_MATURITY],
        format_func=lambda m: {
            HORIZON_DATE_SLIDER: (
                f"Kereskedési nap kiválasztása ({first_issuance_date} → {last_maturity_date})"
            ),
            "peak_stress": "Legnagyobb kockázatú nap (csúcsstressz)",
            HORIZON_FINAL_MATURITY: f"Végső lejárat ({last_maturity_date})",
        }[m],
        horizontal=True,
    )

    if valuation_mode == HORIZON_DATE_SLIDER:
        default_idx = max(0, len(sorted_trading_dates) // 2)
        target_portfolio_date = st.select_slider(
            label="Értékelési nap:",
            options=sorted_trading_dates,
            value=sorted_trading_dates[default_idx],
        )
        cutoff_label = (
            f"vizsgált nap: {target_portfolio_date.strftime('%Y-%m-%d')}"
        )
    elif valuation_mode == HORIZON_FINAL_MATURITY:
        target_portfolio_date = last_maturity_date
        cutoff_label = f"végső lejárat: {last_maturity_date.strftime('%Y-%m-%d')}"
    else:
        target_portfolio_date = last_maturity_date
        cutoff_label = "max. stressznap"

    snapshots = evaluate_portfolio_book_positions(
        portfolio=portfolio,
        catalog=catalog,
        valuation_mode=valuation_mode,
        target_portfolio_date=target_portfolio_date,
    )
    if not snapshots:
        return

    use_rich_portfolio_signals = st.checkbox(
        label=RICH_SIGNALS_CHECKBOX_LABEL,
        value=False,
        key="portfolio_use_rich_signals",
        help=RICH_SIGNALS_CHECKBOX_HELP,
    )

    with st.spinner("Portfóliószintű 5 stratégiás fedezési PnL összesítése..."):
        strat_aggregates, timeline_df = aggregate_portfolio_hedging_strategies(
            portfolio=portfolio,
            snapshots=snapshots,
            catalog=catalog,
            valuation_mode=valuation_mode,
            target_portfolio_date=target_portfolio_date,
            use_rich_signals=use_rich_portfolio_signals,
        )

    unhedged_agg = strat_aggregates[STRATEGY_UNHEDGED_LABEL]
    bs_agg = strat_aggregates[STRATEGY_BS_LABEL]
    cons_agg = strat_aggregates[STRATEGY_FINGPT_CONS_LABEL]
    bal_agg = strat_aggregates[STRATEGY_FINGPT_BAL_LABEL]

    # Section A: Secondary-market book value, Greeks, and per-stock netting
    st.markdown(
        f"#### A) Portfólió aktuális kockázatai és részvényenkénti összesítés — "
        f"*{cutoff_label}*"
    )

    total_nominal = sum(s.nominal_usd for s in snapshots)
    active_snaps = [s for s in snapshots if s.is_active_on_date]
    active_nominal = sum(s.nominal_usd for s in active_snaps)
    total_dip = sum(s.dip_liability_usd for s in active_snaps)

    hedged_book_value_fingpt = active_nominal + bal_agg.total_terminal_pnl_usd
    hedged_book_value_bs = active_nominal + bs_agg.total_terminal_pnl_usd

    total_hedge_notional = sum(abs(s.dollar_delta_usd) for s in active_snaps)
    peak_hedge_notional = sum(abs(s.peak_dollar_delta_usd) for s in active_snaps)
    net_gamma_usd = sum(s.dollar_gamma_usd for s in active_snaps)
    net_vega_usd = sum(s.dollar_vega_usd for s in active_snaps)
    net_vanna_usd = sum(s.dollar_vanna_usd for s in active_snaps)
    knocked_cnt = sum(
        1 for s in active_snaps if KNOCKED_IN_STATUS_LABEL in s.status_label
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        label="Aktív névérték",
        value=f"${active_nominal:,.0f}",
        delta=f"{len(active_snaps)} / {len(snapshots)} db BRC ({knocked_cnt} knock-in)",
    )
    k2.metric(
        label="FinGPT fedezett érték",
        value=f"${hedged_book_value_fingpt:,.2f}",
        delta=format_signed_usd_delta(
            bal_agg.total_terminal_pnl_usd,
            f"PnL (BS könyv: {hedged_book_value_bs:,.2f} USD)",
        ),
    )
    k3.metric(
        label="Fedezetlen DIP-kitettség",
        value=f"${total_dip:,.2f}",
        delta=(
            f"{(total_dip / max(1.0, active_nominal)) * PERCENT_MULTIPLIER:.2f}% "
            "aktív névértékre"
        ),
        delta_color="normal" if total_dip == 0.0 else "inverse",
    )
    k4.metric(
        label="Szükséges fedezet (|Δ|)",
        value=f"${total_hedge_notional:,.2f}",
        delta=f"Eddigi csúcs |Δ|: ${peak_hedge_notional:,.0f}",
    )
    k5.metric(
        label="Gamma (1% mozgásra)",
        value=f"${net_gamma_usd:+,.2f}",
        delta=f"Vanna: ${net_vanna_usd:+,.2f}",
    )
    k6.metric(
        label="Vega (+1% vol.-ra)",
        value=f"${net_vega_usd:+,.2f}",
        delta="Volatilitási kitettség",
    )

    agg_df = aggregate_underlying_exposures(snapshots)
    ch_c1, ch_c2 = st.columns(2)
    with ch_c1:
        st.plotly_chart(
            build_ticker_exposure_chart(agg_df),
            use_container_width=True,
        )
    with ch_c2:
        st.plotly_chart(
            build_barrier_buffer_chart(snapshots),
            use_container_width=True,
        )

    if not agg_df.empty:
        st.markdown("##### Részvényenkénti nettósított fedezeti könyv")
        display_agg_df = agg_df.copy()
        signed_cols = (COL_NET_GAMMA, COL_NET_VEGA)
        for col_usd in (
                COL_ACTIVE_NOMINAL,
                COL_UNHEDGED_DIP,
                COL_CURR_HEDGE,
                COL_PEAK_HEDGE,
                COL_NET_GAMMA,
                COL_NET_VEGA,
        ):
            display_agg_df[col_usd] = display_agg_df[col_usd].map(
                lambda v, signed=col_usd in signed_cols: (
                    f"${v:+,.2f}" if signed else f"${v:,.2f}"
                )
            )
        display_agg_df[COL_CURR_SHARES] = display_agg_df[COL_CURR_SHARES].map(
            lambda v: f"{v:.3f} db"
        )
        display_agg_df[COL_PEAK_SHARES] = display_agg_df[COL_PEAK_SHARES].map(
            lambda v: f"{v:.3f} db"
        )
        st.dataframe(display_agg_df, use_container_width=True, hide_index=True)

    st.divider()

    # Section B: Aggregated 5-strategy hedging comparison
    st.markdown(
        f"#### B) Az 5 fedezési stratégia összesített hatása a portfólióra — "
        f"*{cutoff_label}*"
    )

    fin_vs_bs_usd = bal_agg.total_terminal_pnl_usd - bs_agg.total_terminal_pnl_usd
    tc_saved_usd = (
        bs_agg.total_transaction_costs_usd - cons_agg.total_transaction_costs_usd
    )
    dd_saved_usd = (
        bal_agg.portfolio_max_drawdown_usd - bs_agg.portfolio_max_drawdown_usd
    )

    unhedged_ret_pct = (
        unhedged_agg.total_terminal_pnl_usd / max(1.0, active_nominal)
    ) * PERCENT_MULTIPLIER
    bs_vs_unhedged_usd = (
        bs_agg.total_terminal_pnl_usd - unhedged_agg.total_terminal_pnl_usd
    )

    hk1, hk2, hk3, hk4, hk5 = st.columns(5)
    hk1.metric(
        label="1. Fedezetlen PnL",
        value=f"${unhedged_agg.total_terminal_pnl_usd:+,.2f}",
        delta=f"{unhedged_ret_pct:+.2f}% aktív névértékre",
        help=(
            f"Fedezetlen max. drawdown: "
            f"${unhedged_agg.portfolio_max_drawdown_usd:,.2f}"
        ),
    )
    hk2.metric(
        label="2. Klasszikus BS portfólió PnL",
        value=f"${bs_agg.total_terminal_pnl_usd:+,.2f}",
        delta=format_signed_usd_delta(bs_vs_unhedged_usd, "vs. fedezetlen"),
        help=(
            f"BS fedezett könyv: ${hedged_book_value_bs:,.2f} | "
            f"BS tranzakciós költség: ${bs_agg.total_transaction_costs_usd:,.2f}"
        ),
    )
    hk3.metric(
        label="4. FinGPT kiegyensúlyozott PnL",
        value=f"${bal_agg.total_terminal_pnl_usd:+,.2f}",
        delta=format_signed_usd_delta(fin_vs_bs_usd, "vs. klasszikus BS"),
        help=(
            f"FinGPT fedezett könyv: ${hedged_book_value_fingpt:,.2f} | "
            f"FinGPT kiegyensúlyozott TC: ${bal_agg.total_transaction_costs_usd:,.2f}"
        ),
    )
    hk4.metric(
        label="Megtakarított tranzakciós költség",
        value=f"${tc_saved_usd:+,.2f}",
        delta=(
            f"BS: {bs_agg.total_transaction_costs_usd:,.2f} → "
            f"konzervatív: {cons_agg.total_transaction_costs_usd:,.2f} USD"
        ),
        delta_color="off",
    )
    hk5.metric(
        label="Legnagyobb visszaesés (FinGPT kiegy.)",
        value=f"${bal_agg.portfolio_max_drawdown_usd:,.2f}",
        delta=format_signed_usd_delta(
            dd_saved_usd,
            f"vs. BS ({bs_agg.portfolio_max_drawdown_usd:,.2f} USD)",
        ),
    )

    p_col1, p_col2 = st.columns([1.35, 1.0])
    with p_col1:
        st.plotly_chart(
            build_portfolio_cumulative_pnl_chart(
                timeline_df=timeline_df,
                num_active=len(active_snaps),
                active_nominal_usd=active_nominal or total_nominal,
                cutoff_label=cutoff_label,
            ),
            use_container_width=True,
        )
    with p_col2:
        st.plotly_chart(
            build_per_brc_strategy_bar_chart(strat_aggregates, portfolio),
            use_container_width=True,
        )

    st.markdown("##### Egyedi BRC-k értékelési és fedezési könyve")
    book_rows = []
    for s in snapshots:
        bs_brc_pnl = bs_agg.per_brc_terminal_pnl.get(s.isin, 0.0)
        fg_brc_pnl = bal_agg.per_brc_terminal_pnl.get(s.isin, 0.0)
        nom_s = s.nominal_usd if s.is_active_on_date else 0.0
        book_rows.append(
            {
                "ISIN kód": s.isin,
                "Típus": format_product_type_alias(s.product_type_label),
                "Kosár": s.basket_label,
                "Worst-of": f"{s.worst_of_ticker} ({s.worst_of_perf_pct:.1f}%)",
                "Értékelési nap": str(s.eval_date),
                "Névérték ($)": round(nom_s, 2),
                "DIP-kitettség ($)": round(s.dip_liability_usd, 2),
                "Fedezeti részvény (db)": round(s.hedge_shares_worst_of, 3),
                "Klasszikus BS PnL ($)": f"${bs_brc_pnl:+.2f}",
                "BS fedezett könyv ($)": round(nom_s + bs_brc_pnl, 2),
                "FinGPT kiegyensúlyozott PnL ($)": f"${fg_brc_pnl:+.2f}",
                "FinGPT fedezett könyv ($)": round(nom_s + fg_brc_pnl, 2),
                "FinGPT előny ($)": f"${fg_brc_pnl - bs_brc_pnl:+.2f}",
                "Státusz": s.status_label,
            }
        )
    book_df = pd.DataFrame(book_rows)
    st.dataframe(book_df, use_container_width=True, hide_index=True)

    csv_bytes = book_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Teljes portfóliókönyv és fedezési mérleg letöltése CSV formátumban",
        data=csv_bytes,
        file_name=f"BRC_Portfolio_Book_{target_portfolio_date.strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


def build_lifecycle_mtm_chart(
    lifecycle_res: LifecycleEvaluationResult,
) -> go.Figure:
    """
    Plots the BRC secondary-market price, underlying paths, and DIP option value.

    Why: Shows on one dual-axis chart how stock drops increase the embedded
    barrier put value and pull down the secondary-market BRC price.
    """
    df = lifecycle_res.history_df
    contract = lifecycle_res.contract
    barrier_pct = contract.underlyings[0].barrier_percent * PERCENT_MULTIPLIER

    fig = go.Figure()

    palette = ["#38BDF8", "#818CF8", "#F472B6"]
    for idx, u in enumerate(contract.underlyings):
        col_name = f"perf_{u.ticker}_pct"
        if col_name in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df["date"],
                    y=df[col_name],
                    mode="lines",
                    name=f"{u.ticker} pálya (%)",
                    line=dict(
                        color=palette[idx % len(palette)],
                        width=1.6,
                        dash="dot" if len(contract.underlyings) > 1 else "solid",
                    ),
                )
            )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dirty_price_pct"],
            mode="lines",
            name="BRC másodpiaci ára (%)",
            line=dict(color="#10B981", width=3.0),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dip_value_pct"],
            mode="lines",
            name="DIP-opció értéke (%)",
            line=dict(color="#FFFFFF", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(255, 255, 255, 0.12)",
            yaxis="y2",
        )
    )

    fig.add_hline(
        y=100.0,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text="100% névérték / strike",
        annotation_position="top left",
    )
    fig.add_hline(
        y=barrier_pct,
        line_dash="solid",
        line_color="#EF4444",
        line_width=2,
        annotation_text=f"Knock-in korlát ({barrier_pct:.0f}%)",
        annotation_position="bottom left",
    )

    if lifecycle_res.is_knocked_in and lifecycle_res.knock_in_date is not None:
        knock_in_x_ms = float(
            pd.Timestamp(lifecycle_res.knock_in_date).timestamp()
            * EPOCH_MS_MULTIPLIER
        )
        fig.add_vline(
            x=knock_in_x_ms,
            line_dash="dashdot",
            line_color="#EF4444",
            annotation_text=f"Korlátáttörés: {lifecycle_res.knock_in_date}",
        )

    if lifecycle_res.is_called_early and lifecycle_res.early_call_date is not None:
        early_call_x_ms = float(
            pd.Timestamp(lifecycle_res.early_call_date).timestamp()
            * EPOCH_MS_MULTIPLIER
        )
        fig.add_vline(
            x=early_call_x_ms,
            line_dash="dashdot",
            line_color="#10B981",
            annotation_text=f"Korán visszahívva: {lifecycle_res.early_call_date}",
        )

    fig.update_layout(
        title=build_chart_title_layout(
            f"BRC másodpiaci ára, mögöttes részvények és opcióérték — {contract.isin}"
        ),
        template="plotly_dark",
        height=450,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP, b=25),
        xaxis_title="Dátum",
        yaxis=dict(title="Árfolyam / teljesítmény (% névérték)"),
        yaxis2=dict(
            title="Beágyazott DIP-opció (% névérték)",
            overlaying="y",
            side="right",
            range=[0, max(35.0, float(df["dip_value_pct"].max()) * 1.25)],
            showgrid=False,
        ),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_first_order_greeks_chart(
    df: pd.DataFrame,
    inspected_date: Optional[date] = None,
) -> go.Figure:
    """
    Plots issuer-side Delta and Vega over the contract lifecycle.

    Why: Highlights how hedging sensitivity and volatility exposure evolve,
    with an optional cursor line when inspecting a single trading day.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dip_delta"],
            mode="lines",
            name="Delta (Δ)",
            line=dict(color=GREEKS_PRIMARY_LINE_COLOR, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dip_vega"],
            mode="lines",
            name="Vega (ν, % / +1% IV)",
            line=dict(color=GREEKS_SECONDARY_LINE_COLOR, width=2.0, dash="dot"),
            yaxis="y2",
        )
    )

    if inspected_date is not None:
        cursor_ms = float(
            pd.Timestamp(inspected_date).timestamp() * EPOCH_MS_MULTIPLIER
        )
        fig.add_vline(
            x=cursor_ms,
            line_dash="dot",
            line_color=GREEKS_CURSOR_LINE_COLOR,
            annotation_text=f"Vizsgált nap: {inspected_date}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=build_chart_title_layout(
            f"Elsőrendű görögök: delta (Δ) és vega (ν) [{GREEKS_ISSUER_ROLE_LABEL}]"
        ),
        template="plotly_dark",
        height=340,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP - 8, b=20),
        xaxis_title="Dátum",
        yaxis=dict(title="Delta (Δ)"),
        yaxis2=dict(
            title="Vega (% névérték / +1% IV)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_second_order_greeks_chart(
    df: pd.DataFrame,
    inspected_date: Optional[date] = None,
) -> go.Figure:
    """
    Plots issuer-side Gamma and Vanna over the contract lifecycle.

    Why: Shows the sharp spikes in convexity and Delta-volatility coupling
    that occur when the stock nears the knock-in barrier.
    """
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dip_gamma"],
            mode="lines",
            name="Gamma (Γ — korlátközeli ugrás)",
            line=dict(color=GREEKS_PRIMARY_LINE_COLOR, width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["dip_vanna"],
            mode="lines",
            name="Vanna (Delta volatilitás-érzékenysége)",
            line=dict(color=GREEKS_SECONDARY_LINE_COLOR, width=2.0, dash="dot"),
            yaxis="y2",
        )
    )

    if inspected_date is not None:
        cursor_ms = float(
            pd.Timestamp(inspected_date).timestamp() * EPOCH_MS_MULTIPLIER
        )
        fig.add_vline(
            x=cursor_ms,
            line_dash="dot",
            line_color=GREEKS_CURSOR_LINE_COLOR,
            annotation_text=f"Vizsgált nap: {inspected_date}",
            annotation_position="top left",
        )

    fig.update_layout(
        title=build_chart_title_layout(
            f"Másodrendű görögök: gamma (Γ) és vanna"
        ),
        template="plotly_dark",
        height=340,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP - 8, b=20),
        xaxis_title="Dátum",
        yaxis=dict(title="Gamma (Γ)"),
        yaxis2=dict(
            title="Vanna (∂Δ / ∂σ)",
            overlaying="y",
            side="right",
            showgrid=False,
        ),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def render_benchmark_preset_buttons(
    portfolio: Sequence[StructuredBrcTerms],
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
    key_prefix: str,
) -> None:
    """Renders quick-load buttons for the 4 benchmark BRCs without duplicates."""
    bench_cols = st.columns(len(BENCHMARK_PRESETS), gap="small")
    for idx, (col, (label, tkrs, fix_dt, bar_r, ten_y, p_type)) in enumerate(
        zip(bench_cols, BENCHMARK_PRESETS)
    ):
        if col.button(label, key=f"{key_prefix}_{idx}", use_container_width=True):
            existing_match = next(
                (
                    p
                    for p in portfolio
                    if [u.ticker for u in p.underlyings] == tkrs
                    and str(p.initial_fixing_date) == fix_dt
                    and p.product_type == p_type
                ),
                None,
            )
            if existing_match is not None:
                st.session_state["latest_priced_contract"] = existing_match
                st.session_state["selected_lifecycle_isin"] = existing_match.isin
                st.rerun()

            with st.spinner(f"{label} LEAPS és Monte Carlo kalibrálása..."):
                preset_brc = _load_or_create_benchmark_contract(
                    catalog=catalog,
                    theta_service=theta_service,
                    tickers=tkrs,
                    fixing_date_str=fix_dt,
                    barrier_ratio=bar_r,
                    tenor_years=ten_y,
                    product_type=p_type,
                )
                st.session_state["latest_priced_contract"] = preset_brc
                st.session_state["selected_lifecycle_isin"] = preset_brc.isin
                if all(
                    p.isin != preset_brc.isin
                    for p in st.session_state["issued_portfolio"]
                ):
                    st.session_state["issued_portfolio"].append(preset_brc)
                st.rerun()


def render_lifecycle_workspace(
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
) -> None:
    """
    Renders Tab 2: daily BRC lifecycle tracking, Greeks, and stress matrix.

    Why: Lets the user inspect any issued contract at maturity or step through
    individual trading days (defaulting to the highest-stress day).
    """
    st.markdown("### 2. Másodpiaci BRC-életciklus és görögök")

    portfolio = _get_active_portfolio_contracts()

    st.caption(
        "Válassz a portfólióból, vagy tölts be egy mintaszerződést:"
    )
    render_benchmark_preset_buttons(
        portfolio=portfolio,
        catalog=catalog,
        theta_service=theta_service,
        key_prefix="lifecycle_bench",
    )

    if not portfolio:
        st.info(
            "Még nincs árazott vagy kibocsátott BRC a munkamenetben. Árazz be "
            "egy struktúrát az 1. fülön, vagy válassz a fenti benchmarkok közül!"
        )
        return

    isin_list = [p.isin for p in portfolio]
    target_isin = st.session_state.get("selected_lifecycle_isin")
    default_idx = isin_list.index(target_isin) if target_isin in isin_list else 0

    ctrl_c1, ctrl_c2 = st.columns([2.1, 1.5], gap="medium")
    with ctrl_c1:
        selected_isin = st.selectbox(
            label="Vizsgált BRC-struktúra:",
            options=isin_list,
            index=default_idx,
            format_func=lambda code: _format_contract_option(code, portfolio),
        )
        st.session_state["selected_lifecycle_isin"] = selected_isin

    selected_brc = next(p for p in portfolio if p.isin == selected_isin)

    with ctrl_c2:
        maturity_str = selected_brc.final_fixing_date.strftime("%Y-%m-%d")
        horizon_mode = st.radio(
            label="Megjelenítés:",
            options=[HORIZON_FINAL_MATURITY, HORIZON_DATE_SLIDER],
            index=0,
            format_func=lambda m: (
                f"Teljes futamidő ({maturity_str}-ig)"
                if m == HORIZON_FINAL_MATURITY
                else "Egy kiválasztott nap vizsgálata"
            ),
            horizontal=True,
        )

    assets_data = [
        catalog.load_asset_dataset(u.ticker) for u in selected_brc.underlyings
    ]
    analyzer = BrcLifecycleAnalyzer(nominal_value=selected_brc.nominal_value)
    lifecycle_res = get_cached_contract_lifecycle(
        contract=selected_brc,
        catalog=catalog,
    )

    df_hist = lifecycle_res.history_df
    show_slider = horizon_mode == HORIZON_DATE_SLIDER and len(df_hist) > 1

    if show_slider:
        peak_stress_idx = int(df_hist["dip_value_pct"].idxmax())
        available_dates = df_hist["date"].tolist()
        inspected_date = st.select_slider(
            label="Vizsgált kereskedési nap (Alapértelmezett: legnagyobb kockázatú nap):",
            options=available_dates,
            value=available_dates[peak_stress_idx],
            key=f"lifecycle_day_slider_{selected_brc.isin}",
        )
        inspected_row = df_hist.loc[df_hist["date"] == inspected_date].iloc[-1]
        cursor_date: Optional[date] = inspected_date
    else:
        inspected_row = df_hist.iloc[-1]
        inspected_date = inspected_row["date"]
        cursor_date = None

    d_val = _clean_signed_zero(float(inspected_row["dip_delta"]))
    g_val = _clean_signed_zero(float(inspected_row["dip_gamma"]))
    v_val = _clean_signed_zero(float(inspected_row["dip_vega"]))
    t_val = _clean_signed_zero(float(inspected_row["dip_theta"]))
    vanna_val = _clean_signed_zero(float(inspected_row["dip_vanna"]))

    peak_abs_delta = float(df_hist["dip_delta"].abs().max())
    peak_abs_gamma = float(df_hist["dip_gamma"].abs().max())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        label="Másodpiaci ár",
        value=f"{float(inspected_row['dirty_price_pct']):.2f}%",
        delta=f"Felhalmozott kupon nélkül: {float(inspected_row['clean_price_pct']):.2f}%",
        delta_color="off",
    )
    k2.metric(
        label=f"Leggyengébb({inspected_row['worst_of_ticker']})",
        value=f"{float(inspected_row['worst_of_perf_pct']):.2f}%",
        delta=f"{float(inspected_row['worst_of_perf_pct']) - 100.0:+.2f}%",
        help="A kosár legrosszabbul teljesítő (worst-of) részvénye a kezdeti árhoz képest.",
    )
    k3.metric(
        label="Korlátpuffer",
        value=f"{float(inspected_row['barrier_distance_pct']):+.2f}%",
        delta=(
            "Korlát áttörve (knock-in)"
            if lifecycle_res.is_knocked_in
            else (
                f"Korán visszahívva: {lifecycle_res.early_call_date}"
                if lifecycle_res.is_called_early
                else f"Eddigi min.: {float(df_hist['barrier_distance_pct'].min()):+.1f}%"
            )
        ),
        delta_color="inverse" if lifecycle_res.is_knocked_in else "off",
    )
    k4.metric(
        label="Delta (Δ)",
        value=f"{d_val:+.4f}",
        delta=f"Max. |Δ|: {peak_abs_delta:.3f}",
        delta_color="off",
        help=(
            f"A fedezethez szükséges részvénykitettség aránya "
            f"(dollárban: ${d_val * selected_brc.nominal_value:+.1f})."
        ),
    )
    k5.metric(
        label="Korlát gamma (Γ)",
        value=f"{g_val:+.4f}",
        delta=f"Vanna: {vanna_val:+.3f} | max.: {peak_abs_gamma:.2f}",
        delta_color="off",
        help="Milyen gyorsan változik a Delta az árfolyam elmozdulásakor (a korlátnál ugrik meg).",
    )
    k6.metric(
        label="Vega (ν)",
        value=f"{v_val:+.3f}%",
        delta=f"Θ: {t_val:+.4f}%/nap",
        delta_color="off",
        help="Az opció értékének változása +1 százalékpontos volatilitás-emelkedésre.",
    )

    mtm_fig = build_lifecycle_mtm_chart(lifecycle_res)
    if cursor_date is not None:
        cursor_ms = float(
            pd.Timestamp(cursor_date).timestamp() * EPOCH_MS_MULTIPLIER
        )
        mtm_fig.add_vline(
            x=cursor_ms,
            line_dash="dot",
            line_color=GREEKS_CURSOR_LINE_COLOR,
            annotation_text=f"Vizsgált nap: {cursor_date}",
            annotation_position="top right",
        )
    st.plotly_chart(mtm_fig, use_container_width=True)

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        fig_first = build_first_order_greeks_chart(
            df=df_hist,
            inspected_date=cursor_date,
        )
        st.plotly_chart(fig_first, use_container_width=True)

    with g_col2:
        fig_second = build_second_order_greeks_chart(
            df=df_hist,
            inspected_date=cursor_date,
        )
        st.plotly_chart(fig_second, use_container_width=True)

    st.markdown(
        "#### Spot × implikált volatilitás stresszmátrix "
        "(másodpiaci ár % | nettó delta)"
    )
    inspected_lifecycle = analyzer.evaluate_contract_lifecycle(
        contract=selected_brc,
        assets_data=assets_data,
        valuation_end_date=inspected_date,
    )
    stress_df = analyzer.build_spot_vol_stress_matrix(inspected_lifecycle)
    st.dataframe(stress_df, use_container_width=True, hide_index=True)


class FastCachedGreeksCalculator(GreeksCalculator):
    """
    Caches daily CRN Monte Carlo Greeks across multi-strategy backtest runs.

    Why: All hedging strategies evaluate the exact same daily price path;
    caching base DIP, Delta, and Gamma while skipping unused Vega/Vanna bumps
    speeds up multi-strategy backtests considerably.
    """

    def __init__(self, pricing_engine: BrcProductGenerator) -> None:
        super().__init__(pricing_engine=pricing_engine)
        self._daily_cache: Dict[Tuple[float, ...], BasketGreeksSnapshot] = {}

    def calculate_basket_greeks(
        self,
        spot_prices: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        remaining_tenor_years: float,
        initial_spots: Optional[Sequence[float]] = None,
        coupon_rate: float = 0.0,
        coupon_frequency: str = "quarterly",
        barrier_already_breached: bool = False,
        is_american: bool = True,
    ) -> BasketGreeksSnapshot:
        """Computes or returns cached daily CRN Delta, Gamma, and DIP/BRC values."""
        cache_key = (
            tuple(round(float(s), 4) for s in spot_prices)
            + tuple(round(float(v), 4) for v in volatilities)
            + (
                round(float(remaining_tenor_years), 5),
                float(barrier_already_breached),
            )
        )
        if cache_key in self._daily_cache:
            return self._daily_cache[cache_key]

        reference_spots = (
            list(initial_spots) if initial_spots is not None else list(spot_prices)
        )
        _, _, _, base_dip, deltas, gammas = self._compute_base_dip_and_spot_greeks(
            spot_prices=spot_prices,
            reference_spots=reference_spots,
            barrier_levels=barrier_levels,
            risk_free_rate=risk_free_rate,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
            correlation_matrix=correlation_matrix,
            remaining_tenor_years=remaining_tenor_years,
            barrier_already_breached=barrier_already_breached,
            is_american=is_american,
        )
        fixed_leg_pv = self._calculate_fixed_leg_pv(
            risk_free_rate=risk_free_rate,
            remaining_tenor_years=remaining_tenor_years,
            coupon_rate=coupon_rate,
            coupon_frequency=coupon_frequency,
        )

        num_assets = len(spot_prices)
        snapshot = BasketGreeksSnapshot(
            dip_value_pct=base_dip,
            brc_value_pct=fixed_leg_pv - base_dip,
            deltas=deltas,
            gammas=gammas,
            cross_gamma_matrix=np.diag(np.asarray(gammas, dtype=float)),
            vegas=[0.0] * num_assets,
            vannas=[0.0] * num_assets,
        )
        self._daily_cache[cache_key] = snapshot
        return snapshot


def resolve_contract_early_call_date(
    contract: StructuredBrcTerms,
    assets_data: Sequence[HistoricalAssetData],
) -> Optional[str]:
    """
    Finds the ISO early call date (YYYY-MM-DD) for callable/autocallable BRCs.

    Why: Keeps the portfolio hedger synchronized with the lifecycle analyzer
    so hedging stops immediately once a note is redeemed early at par.
    """
    if contract.product_type == BrcType.STANDARD:
        return None

    lifecycle_cache = st.session_state.setdefault("portfolio_lifecycle_cache", {})
    cache_key = f"{contract.isin}_v2"
    if cache_key in lifecycle_cache:
        lc_res = lifecycle_cache[cache_key]
    else:
        analyzer = BrcLifecycleAnalyzer(nominal_value=contract.nominal_value)
        lc_res = analyzer.evaluate_contract_lifecycle(
            contract=contract,
            assets_data=assets_data,
            valuation_end_date=contract.final_fixing_date,
        )
        lifecycle_cache[cache_key] = lc_res

    if not lc_res.is_called_early or lc_res.early_call_date is None:
        return None

    call_dt = lc_res.early_call_date
    if isinstance(call_dt, str):
        return call_dt[:10]
    return pd.Timestamp(call_dt).strftime("%Y-%m-%d")


def _align_sentiment_frame_causally(
    sent_df: pd.DataFrame,
    date_index: pd.DatetimeIndex,
    date_col: str,
    score_col: str,
) -> List[float]:
    """
    Rolls weekend and holiday news forward to the next trading session.

    Why: Preserves non-trading-day headlines while preventing look-ahead bias.
    """
    clean_df = sent_df.dropna(subset=[date_col, score_col]).copy()
    clean_df[date_col] = pd.to_datetime(clean_df[date_col]).dt.normalize()
    clean_df[score_col] = pd.to_numeric(
        clean_df[score_col], errors="coerce"
    ).clip(SENTIMENT_MIN_BOUND, SENTIMENT_MAX_BOUND)
    clean_df = clean_df.dropna(subset=[score_col])

    trading_days = date_index.normalize().sort_values()
    if len(trading_days) == 0 or clean_df.empty:
        return [NEUTRAL_FILL_SCORE] * len(date_index)

    trading_ns = trading_days.asi8
    news_ns = clean_df[date_col].astype("datetime64[ns]").asi8
    positions = np.searchsorted(trading_ns, news_ns, side="left")

    valid_mask = positions < len(trading_days)
    if not np.any(valid_mask):
        return [NEUTRAL_FILL_SCORE] * len(date_index)

    mapped_df = clean_df.loc[valid_mask].copy()
    mapped_df["trading_date"] = trading_days[positions[valid_mask]]

    daily_scores = (
        mapped_df.groupby("trading_date")[score_col]
        .mean()
        .clip(SENTIMENT_MIN_BOUND, SENTIMENT_MAX_BOUND)
    )
    aligned = (
        daily_scores.reindex(date_index.normalize())
        .fillna(NEUTRAL_FILL_SCORE)
        .astype(float)
    )
    return [round(val, 4) for val in aligned.tolist()]


def resolve_sentiment_parquet_path(ticker: str) -> Optional[Path]:
    """Searches standard local data folders for a ticker's FinGPT Parquet cache."""
    filename = f"{ticker.upper().strip()}{SENTIMENT_PARQUET_SUFFIX}"
    for directory in SENTIMENT_SEARCH_DIRECTORIES:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None


def _to_naive_calendar_days(values: object) -> np.ndarray:
    """
    Converts date-like inputs into timezone-naive datetime64[D] arrays.

    Why: Prevents silent mismatches between Parquet microsecond timestamps
    and pandas nanosecond indexes during binary-search date alignment.
    """
    dt_index = pd.DatetimeIndex(pd.to_datetime(values))
    if dt_index.tz is not None:
        dt_index = dt_index.tz_localize(None)
    return dt_index.normalize().to_numpy(dtype="datetime64[D]")


def load_cached_fingpt_parquet(
    ticker: str,
    date_index: pd.DatetimeIndex,
) -> Optional[List[float]]:
    """
    Loads pre-scored FinGPT daily sentiment from Parquet and aligns to trading days.

    Why: Rolls weekend and after-hours headlines forward to the next open while
    dropping older pre-issuance headlines outside the lookback window.
    """
    parquet_path = resolve_sentiment_parquet_path(ticker)
    if parquet_path is None or len(date_index) == 0:
        return None

    try:
        df = pd.read_parquet(parquet_path)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read FinGPT cache '%s': %s", parquet_path, exc)
        return None

    if df.empty or "mean_sentiment_score" not in df.columns:
        return None

    trading_days = _to_naive_calendar_days(date_index)
    raw_news_dates = df["date"] if "date" in df.columns else df.index
    news_days = _to_naive_calendar_days(raw_news_dates)

    min_allowed_day = trading_days[0] - np.timedelta64(
        PRE_FIXING_LOOKBACK_DAYS, "D"
    )
    max_allowed_day = trading_days[-1]
    in_window_mask = (news_days >= min_allowed_day) & (news_days <= max_allowed_day)
    if not np.any(in_window_mask):
        return None

    window_df = df.loc[in_window_mask].copy()
    window_news_days = news_days[in_window_mask]
    next_indices = np.searchsorted(trading_days, window_news_days, side="left")
    valid_mask = next_indices < len(trading_days)
    if not np.any(valid_mask):
        return None

    aligned_df = window_df.loc[valid_mask].copy()
    aligned_df["trading_day"] = trading_days[next_indices[valid_mask]]

    count_cols = {"positive_count", "negative_count", "neutral_count"}
    if count_cols.issubset(aligned_df.columns):
        agg = aligned_df.groupby("trading_day")[
            ["positive_count", "negative_count", "neutral_count"]
        ].sum()
        denom = (
            agg["positive_count"]
            + agg["negative_count"]
            + agg["neutral_count"] * NEUTRAL_DILUTION_WEIGHT
        )
        daily_scores = np.where(
            denom > 0.0,
            (agg["positive_count"] - agg["negative_count"]) / denom,
            NEUTRAL_FILL_SCORE,
        )
        score_by_day = dict(zip(agg.index, daily_scores))
    else:
        score_by_day = (
            aligned_df.groupby("trading_day")["mean_sentiment_score"]
            .mean()
            .to_dict()
        )

    return [
        round(
            float(
                np.clip(
                    score_by_day.get(day, NEUTRAL_FILL_SCORE),
                    SENTIMENT_MIN_BOUND,
                    SENTIMENT_MAX_BOUND,
                )
            ),
            4,
        )
        for day in trading_days
    ]


def _load_external_fingpt_csv(
    ticker: str,
    date_index: pd.DatetimeIndex,
) -> Optional[List[float]]:
    """Loads an optional pre-scored FinGPT CSV file if present in data/raw."""
    csv_path = CACHE_DIRECTORY_PATH / f"{ticker.upper()}_fingpt_sentiment.csv"
    if not csv_path.exists():
        return None

    try:
        sent_df = pd.read_csv(csv_path)
        if "date" not in sent_df.columns or "sentiment_score" not in sent_df.columns:
            return None
        return _align_sentiment_frame_causally(
            sent_df=sent_df,
            date_index=date_index,
            date_col="date",
            score_col="sentiment_score",
        )
    except Exception as exc:
        logger.warning("Failed to load FinGPT CSV for %s: %s", ticker, exc)
        return None


def derive_historical_sentiment_signal(
    ticker: str,
    prices_df: pd.DataFrame,
    date_index: pd.DatetimeIndex,
    initial_spot: float,
    barrier_level: float,
) -> Tuple[List[float], str]:
    """
    Returns causal daily sentiment scores in [-1, +1] along with their data source.

    Why: Uses pre-scored FinGPT Parquet/CSV files first and falls back to a
    causal price-momentum proxy only if no cached news file is found.
    """
    parquet_scores = load_cached_fingpt_parquet(ticker=ticker, date_index=date_index)
    if parquet_scores is not None:
        return (
            parquet_scores,
            f"Valós Hugging Face + FinGPT ({ticker.upper()}{SENTIMENT_PARQUET_SUFFIX})",
        )

    csv_scores = _load_external_fingpt_csv(ticker=ticker, date_index=date_index)
    if csv_scores is not None:
        return csv_scores, f"Valós FinGPT CSV ({ticker.upper()}_fingpt_sentiment.csv)"

    slice_df = prices_df.loc[date_index].copy()
    for col_cand in SENTIMENT_COLUMN_CANDIDATES:
        if col_cand in slice_df.columns:
            series = pd.to_numeric(slice_df[col_cand], errors="coerce")
            if series.notna().any() and (series.abs() > 0.0).any():
                return (
                    series.fillna(0.0).clip(-1.0, 1.0).tolist(),
                    f"Valós FinGPT Parquet ({col_cand})",
                )

    close_s = slice_df["Close"].astype(float)
    ret_1d = close_s.pct_change(1).fillna(0.0)
    ret_5d = close_s.pct_change(5).fillna(ret_1d)
    vol_10d = ret_1d.rolling(10, min_periods=2).std().fillna(0.015) + 0.005

    mom_score = (ret_5d / (vol_10d * np.sqrt(5.0))).clip(-2.2, 2.2) / 2.2
    buffer_init = max(1e-4, initial_spot - barrier_level)
    prox_s = (1.0 - (close_s - barrier_level) / buffer_init).clip(0.0, 1.0)

    raw_scores: List[float] = []
    for m_val, p_val, r1_val in zip(mom_score, prox_s, ret_1d):
        if p_val >= 0.65 and r1_val > 0.012:
            score = min(1.0, 0.55 + float(m_val) * 0.45)
        elif p_val > 0.25 and m_val < 0.0:
            score = max(-1.0, float(m_val) - 0.25 * float(p_val))
        else:
            score = float(m_val)
        raw_scores.append(round(score, 4))

    return raw_scores, "Kauzális momentum- és korlátproxy (nincs előre pontozott CSV)"


def build_unhedged_baseline_summary(
    bs_summary: HedgingBacktestSummary,
) -> HedgingBacktestSummary:
    """
    Builds an unhedged (0-share) baseline using the same option price series.

    Why: Shows the issuer's raw PnL swings if no delta hedge is maintained.
    """
    records: List[DailyHedgingStepRecord] = []
    initial_dip_usd = (
        bs_summary.daily_records[0].dip_asset_usd
        if bs_summary.daily_records
        else 0.0
    )

    for rec in bs_summary.daily_records:
        cash_bal = -initial_dip_usd
        net_pnl = cash_bal + rec.dip_asset_usd
        records.append(
            DailyHedgingStepRecord(
                date=rec.date,
                spot_price=rec.spot_price,
                moneyness_pct=rec.moneyness_pct,
                brc_fair_value_usd=rec.brc_fair_value_usd,
                dip_asset_usd=rec.dip_asset_usd,
                raw_sentiment=rec.raw_sentiment,
                smoothed_sentiment=0.0,
                active_regime=rec.active_regime,
                target_shares=0.0,
                traded_shares=0.0,
                transaction_cost_usd=0.0,
                hedge_portfolio_usd=cash_bal,
                net_hedging_pnl_usd=net_pnl,
            )
        )

    pnl_arr = np.array([r.net_hedging_pnl_usd for r in records], dtype=float)
    pnl_diffs = np.diff(pnl_arr) if len(pnl_arr) > 1 else np.array([0.0])
    pnl_vol = float(np.std(pnl_diffs) * np.sqrt(float(TRADING_DAYS_PER_YEAR)))
    running_peak = np.maximum.accumulate(pnl_arr)
    max_dd = float(np.min(pnl_arr - running_peak))

    return HedgingBacktestSummary(
        strategy_name=STRATEGY_UNHEDGED_LABEL,
        terminal_hedging_pnl_usd=float(pnl_arr[-1]) if len(pnl_arr) > 0 else 0.0,
        pnl_volatility_usd=pnl_vol,
        max_drawdown_usd=max_dd,
        total_transaction_costs_usd=0.0,
        total_shares_traded=0.0,
        barrier_breached=bs_summary.barrier_breached,
        daily_records=records,
    )


def run_five_strategy_hedging_suite(
    contract: StructuredBrcTerms,
    assets_data: Sequence[HistoricalAssetData],
    transaction_cost_bps: float,
    alpha_scale: float,
    beta_scale: float,
    valuation_end_date: date,
    use_rich_signals: bool = False,
) -> Dict[str, HedgingBacktestSummary]:
    """
    Runs unhedged, classical Black-Scholes, and 3 FinGPT hedging strategies.

    Why: Uses constant issuance IV and a shared CRN Greek cache so all five
    strategies are compared cleanly on identical option valuations.
    """
    results_cache = st.session_state.setdefault("hedging_results_cache", {})
    greeks_cache = st.session_state.setdefault("hedging_greeks_cache", {})
    meta_cache = st.session_state.setdefault("hedging_metadata_cache", {})

    early_call_str = resolve_contract_early_call_date(
        contract=contract,
        assets_data=assets_data,
    )

    suite_cache_key = (
        contract.isin,
        round(float(transaction_cost_bps), 2),
        round(float(alpha_scale), 2),
        round(float(beta_scale), 2),
        str(valuation_end_date),
        str(early_call_str),
        bool(use_rich_signals),
    )
    if suite_cache_key in results_cache:
        return results_cache[suite_cache_key]

    start_ts = pd.Timestamp(contract.initial_fixing_date)
    end_ts = min(
        pd.Timestamp(contract.final_fixing_date),
        pd.Timestamp(valuation_end_date),
    )
    if end_ts < start_ts:
        end_ts = start_ts

    asset_map = {a.ticker: a for a in assets_data}
    common_idx: Optional[pd.DatetimeIndex] = None
    for u in contract.underlyings:
        df_u = asset_map[u.ticker].prices
        idx_slice = df_u.loc[(df_u.index >= start_ts) & (df_u.index <= end_ts)].index
        common_idx = (
            idx_slice if common_idx is None else common_idx.intersection(idx_slice)
        )

    if common_idx is None or len(common_idx) == 0:
        first_df = asset_map[contract.underlyings[0].ticker].prices
        common_idx = first_df.loc[first_df.index <= start_ts].tail(2).index

    dates_str = [ts.strftime("%Y-%m-%d") for ts in common_idx]
    maturity_dt = contract.final_fixing_date
    min_tenor_step = 1.0 / float(TRADING_DAYS_PER_YEAR)
    rem_tenors = [
        max(
            min_tenor_step,
            (maturity_dt - ts.date()).days / float(CALENDAR_DAYS_PER_YEAR),
        )
        for ts in common_idx
    ]

    first_u = contract.underlyings[0]
    first_df = asset_map[first_u.ticker].prices.loc[common_idx]
    rf_rates = (
        first_df["risk_free_rate"].astype(float).tolist()
        if "risk_free_rate" in first_df.columns
        else [contract.risk_free_rate] * len(common_idx)
    )

    if contract.isin not in greeks_cache:
        fast_engine = BrcProductGenerator(
            nominal_value=contract.nominal_value,
            issuer_margin=contract.issuer_margin,
            simulation_count=HEDGING_CRN_SIMULATION_COUNT,
        )
        greeks_cache[contract.isin] = FastCachedGreeksCalculator(
            pricing_engine=fast_engine
        )
    shared_calc: FastCachedGreeksCalculator = greeks_cache[contract.isin]

    fingpt_profiles = [
        (
            STRATEGY_FINGPT_CONS_LABEL,
            SentimentHedgingEngine(
                pre_hedge_alpha=min(1.0, FINGPT_CONS_ALPHA * alpha_scale),
                cliff_dampening_beta=min(1.0, FINGPT_CONS_BETA * beta_scale),
                ema_smoothing_factor=FINGPT_CONS_EMA,
            ),
            FINGPT_CONS_BAND,
        ),
        (
            STRATEGY_FINGPT_BAL_LABEL,
            SentimentHedgingEngine(
                pre_hedge_alpha=min(1.0, DEFAULT_PRE_HEDGE_ALPHA * alpha_scale),
                cliff_dampening_beta=min(
                    1.0, DEFAULT_CLIFF_DAMPENING_BETA * beta_scale
                ),
                ema_smoothing_factor=DEFAULT_EMA_SMOOTHING_FACTOR,
            ),
            FINGPT_BAL_BAND,
        ),
        (
            STRATEGY_FINGPT_AGG_LABEL,
            SentimentHedgingEngine(
                pre_hedge_alpha=min(1.0, FINGPT_AGG_ALPHA * alpha_scale),
                cliff_dampening_beta=min(1.0, FINGPT_AGG_BETA * beta_scale),
                ema_smoothing_factor=FINGPT_AGG_EMA,
            ),
            FINGPT_AGG_BAND,
        ),
    ]

    num_assets = len(contract.underlyings)
    num_days = len(common_idx)
    results: Dict[str, HedgingBacktestSummary] = {}
    sentiment_sources: Dict[str, str] = {}

    init_spots = [u.reference_level for u in contract.underlyings]
    barriers = [u.barrier_level for u in contract.underlyings]
    divs = [u.dividend_yield for u in contract.underlyings]

    per_asset_spots: List[List[float]] = []
    per_asset_vols: List[List[float]] = []
    per_asset_sents: List[List[float]] = []

    for u in contract.underlyings:
        full_df_u = asset_map[u.ticker].prices
        df_u = full_df_u.loc[common_idx]
        per_asset_spots.append(df_u["Close"].astype(float).tolist())
        per_asset_vols.append([float(u.annualized_volatility)] * num_days)
        sent_vals, sent_src = derive_historical_sentiment_signal(
            ticker=u.ticker,
            prices_df=full_df_u,
            date_index=common_idx,
            initial_spot=u.reference_level,
            barrier_level=u.barrier_level,
        )
        per_asset_sents.append(sent_vals)
        sentiment_sources[u.ticker] = sent_src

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

    if num_assets == 1:
        corr_matrix = np.array([[1.0]], dtype=float)
    else:
        corr_matrix = shared_calc._engine._estimate_correlation_matrix(
            assets_data=assets_data,
            target_timestamp=start_ts,
        )

    hedger_bs = SellSidePortfolioHedger(
        greeks_calculator=shared_calc,
        sentiment_engine=fingpt_profiles[1][1],
        transaction_cost_bps=transaction_cost_bps,
        no_trade_band_ratio=0.0,
    )
    bs_sum = hedger_bs.run_basket_backtest(
        strategy_name=STRATEGY_BS_LABEL,
        dates=dates_str,
        spot_matrix=spot_matrix,
        risk_free_rates=rf_rates,
        volatility_matrix=vol_matrix,
        remaining_tenors=rem_tenors,
        initial_spots=init_spots,
        barrier_levels=barriers,
        dividend_yields=divs,
        correlation_matrix=corr_matrix,
        coupon_rate=contract.coupon_rate,
        nominal_value=contract.nominal_value,
        daily_sentiment_matrix=sent_matrix,
        use_sentiment_overlay=False,
        early_call_date=early_call_str,
    )
    results[STRATEGY_UNHEDGED_LABEL] = build_unhedged_baseline_summary(bs_sum)
    results[STRATEGY_BS_LABEL] = bs_sum

    rich_signals = None
    if use_rich_signals:
        rich_loader = get_rich_sentiment_loader()
        rich_signals = rich_loader.build_basket_rich_signals(
            dates_str=dates_str,
            tickers=[u.ticker for u in contract.underlyings],
            fallback_sent_matrix=sent_matrix,
        )

    for label, s_eng, band_r in fingpt_profiles:
        if use_rich_signals and rich_signals is not None:
            hedger_rich = RichSignalPortfolioHedger(
                greeks_calculator=shared_calc,
                sentiment_engine=s_eng,
                transaction_cost_bps=transaction_cost_bps,
                no_trade_band_ratio=band_r,
            )
            results[label] = hedger_rich.run_rich_basket_backtest(
                strategy_name=label,
                dates=dates_str,
                spot_matrix=spot_matrix,
                risk_free_rates=rf_rates,
                volatility_matrix=vol_matrix,
                remaining_tenors=rem_tenors,
                initial_spots=init_spots,
                barrier_levels=barriers,
                dividend_yields=divs,
                correlation_matrix=corr_matrix,
                coupon_rate=contract.coupon_rate,
                nominal_value=contract.nominal_value,
                rich_signals=rich_signals,
                early_call_date=early_call_str,
            )
        else:
            hedger_fg = SellSidePortfolioHedger(
                greeks_calculator=shared_calc,
                sentiment_engine=s_eng,
                transaction_cost_bps=transaction_cost_bps,
                no_trade_band_ratio=band_r,
            )
            results[label] = hedger_fg.run_basket_backtest(
                strategy_name=label,
                dates=dates_str,
                spot_matrix=spot_matrix,
                risk_free_rates=rf_rates,
                volatility_matrix=vol_matrix,
                remaining_tenors=rem_tenors,
                initial_spots=init_spots,
                barrier_levels=barriers,
                dividend_yields=divs,
                correlation_matrix=corr_matrix,
                coupon_rate=contract.coupon_rate,
                nominal_value=contract.nominal_value,
                daily_sentiment_matrix=sent_matrix,
                use_sentiment_overlay=True,
                early_call_date=early_call_str,
            )

    meta_cache[contract.isin] = {
        "early_call_date": early_call_str,
        "sentiment_sources": sentiment_sources,
    }
    results_cache[suite_cache_key] = results
    return results


def build_hedging_pnl_comparison_chart(
    summaries: Dict[str, HedgingBacktestSummary],
    isin_code: str,
    early_call_date: Optional[str] = None,
) -> go.Figure:
    """Plots cumulative net hedging PnL (USD) across all 5 strategies."""
    fig = go.Figure()

    for label, summary in summaries.items():
        dates = [r.date for r in summary.daily_records]
        pnls = [r.net_hedging_pnl_usd for r in summary.daily_records]
        is_primary = label in (STRATEGY_BS_LABEL, STRATEGY_FINGPT_BAL_LABEL)

        fig.add_trace(
            go.Scatter(
                x=dates,
                y=pnls,
                mode="lines",
                name=label,
                line=dict(
                    color=HEDGING_STRATEGY_COLORS.get(label, "#FFFFFF"),
                    width=3.0 if is_primary else 1.8,
                    dash="dot" if label == STRATEGY_UNHEDGED_LABEL else "solid",
                ),
            )
        )

    fig.add_hline(
        y=0.0,
        line_dash="dash",
        line_color="#64748B",
        annotation_text="$0.00 replikációs egyensúly",
        annotation_position="bottom left",
    )

    if early_call_date is not None:
        call_ms = float(
            pd.Timestamp(early_call_date).timestamp() * EPOCH_MS_MULTIPLIER
        )
        fig.add_vline(
            x=call_ms,
            line_dash="dashdot",
            line_color="#10B981",
            annotation_text=f"Korai visszahívás: {early_call_date}",
            annotation_position="top right",
        )

    fig.update_layout(
        title=build_chart_title_layout(
            f"Nettó replikációs PnL ($ USD) idősor — {isin_code}"
        ),
        template="plotly_dark",
        height=455,
        margin=dict(l=20, r=20, t=CHART_MARGIN_STANDARD_TOP + 12, b=25),
        xaxis_title="Kereskedési nap",
        yaxis_title="Nettó fedezési PnL ($ USD)",
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_shares_and_sentiment_chart(
    summaries: Dict[str, HedgingBacktestSummary],
    contract: StructuredBrcTerms,
) -> go.Figure:
    """
    Plots daily hedge share holdings (BS vs. FinGPT) alongside EMA sentiment.

    Why: Shows when holdings cross the 1.0x physical conversion cap (Super-Delta
    zone) and how FinGPT sentiment smooths rebalancing around it.
    """
    fig = go.Figure()
    conv_cap_shares = sum(
        contract.nominal_value / u.reference_level for u in contract.underlyings
    ) / float(len(contract.underlyings))

    for label in (
        STRATEGY_BS_LABEL,
        STRATEGY_FINGPT_CONS_LABEL,
        STRATEGY_FINGPT_BAL_LABEL,
        STRATEGY_FINGPT_AGG_LABEL,
    ):
        rec_list = summaries[label].daily_records
        fig.add_trace(
            go.Scatter(
                x=[r.date for r in rec_list],
                y=[r.target_shares for r in rec_list],
                mode="lines",
                name=label,
                line=dict(
                    color=HEDGING_STRATEGY_COLORS.get(label, "#FFFFFF"),
                    width=2.5 if label == STRATEGY_FINGPT_BAL_LABEL else 1.7,
                ),
            )
        )

    bal_records = summaries[STRATEGY_FINGPT_BAL_LABEL].daily_records
    fig.add_trace(
        go.Scatter(
            x=[r.date for r in bal_records],
            y=[r.smoothed_sentiment for r in bal_records],
            mode="lines",
            name="Simított FinGPT-szentiment (EMA)",
            line=dict(color="#FBBF24", width=1.6, dash="dot"),
            fill="tozeroy",
            fillcolor="rgba(251, 191, 36, 0.08)",
            yaxis="y2",
        )
    )

    fig.add_hline(
        y=conv_cap_shares,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Max. leszállítandó részvénymennyiség (1,0×: {conv_cap_shares:.2f} db)",
        annotation_position="top left",
    )

    fig.update_layout(
        title=build_chart_title_layout(
            "Fedezeti részvények száma (BS vs. FinGPT) és hírszentiment"
        ),
        template="plotly_dark",
        height=475,
        margin=dict(l=20, r=20, t=CHART_MARGIN_MULTI_LEGEND_TOP, b=25),
        xaxis_title="Kereskedési nap",
        yaxis=dict(title="Tartott fedezeti részvény (db)"),
        yaxis2=dict(
            title="FinGPT EMA-szentiment [-1..+1]",
            overlaying="y",
            side="right",
            range=[-1.2, 1.2],
            showgrid=False,
        ),
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def build_transaction_cost_chart(
    summaries: Dict[str, HedgingBacktestSummary],
) -> go.Figure:
    """Plots cumulative transaction costs (USD) over time for the active strategies."""
    fig = go.Figure()

    for label in (
        STRATEGY_BS_LABEL,
        STRATEGY_FINGPT_CONS_LABEL,
        STRATEGY_FINGPT_BAL_LABEL,
        STRATEGY_FINGPT_AGG_LABEL,
    ):
        rec_list = summaries[label].daily_records
        cum_tc = np.cumsum([r.transaction_cost_usd for r in rec_list])
        fig.add_trace(
            go.Scatter(
                x=[r.date for r in rec_list],
                y=cum_tc,
                mode="lines",
                name=label,
                line=dict(
                    color=HEDGING_STRATEGY_COLORS.get(label, "#FFFFFF"),
                    width=2.2,
                ),
            )
        )

    fig.update_layout(
        title=build_chart_title_layout(
            "Kumulált tranzakciós költség ($ USD) a futamidő alatt"
        ),
        template="plotly_dark",
        height=440,
        margin=dict(l=20, r=20, t=CHART_MARGIN_MULTI_LEGEND_TOP, b=25),
        xaxis_title="Kereskedési nap",
        yaxis_title="Kumulált tranzakciós költség ($ USD)",
        legend=build_horizontal_legend_layout(),
    )
    return apply_institutional_chart_style(fig)


def render_hedging_workspace(
    catalog: UniverseCatalogService,
    theta_service: ThetaDataOptionService,
) -> None:
    """
    Renders Tab 3: single-contract hedging backtest comparing Black-Scholes
    delta hedging against FinGPT sentiment-adjusted profiles.
    """
    st.markdown("### 3. Dinamikus fedezés: klasszikus Black–Scholes vs. FinGPT")

    portfolio = _get_active_portfolio_contracts()

    st.caption(
        "Válassz egy kibocsátott BRC-t, vagy tölts be egy mintaszerződést "
        "a fedezési szimulációhoz:"
    )
    render_benchmark_preset_buttons(
        portfolio=portfolio,
        catalog=catalog,
        theta_service=theta_service,
        key_prefix="hedge_bench",
    )

    if not portfolio:
        st.info(
            "Még nincs árazott vagy kibocsátott BRC a munkamenetben. Kattints a "
            "fenti négy intézményi benchmark gomb egyikére, vagy bocsáss ki egy "
            "BRC-t az 1. fülön!"
        )
        return

    isin_list = [p.isin for p in portfolio]
    target_isin = st.session_state.get("selected_lifecycle_isin")
    default_idx = isin_list.index(target_isin) if target_isin in isin_list else 0

    c1, c2, c3, c4 = st.columns([1.9, 1.15, 1.15, 1.15])
    with c1:
        selected_isin = st.selectbox(
            label="Fedezett BRC-struktúra:",
            options=isin_list,
            index=default_idx,
            key="hedging_isin_select",
            format_func=lambda code: _format_contract_option(code, portfolio),
        )
        st.session_state["selected_lifecycle_isin"] = selected_isin

    selected_brc = next(p for p in portfolio if p.isin == selected_isin)

    with c2:
        tc_bps = st.slider(
            label="Tranzakciós költség (bps):",
            min_value=1,
            max_value=30,
            value=10,
            step=1,
            help="Kereskedési és spread-költség (10 bázispont = 0,10% minden "
                "részvényvételre és -eladásra).",
        )
    with c3:
        balanced_alpha = st.slider(
            label="Normál zóna érzékenység (α):",
            min_value=HEDGE_ALPHA_MIN,
            max_value=HEDGE_ALPHA_MAX,
            value=DEFAULT_PRE_HEDGE_ALPHA,
            step=HEDGE_ALPHA_STEP,
            format="%.2f",
            help=(
                "Mennyire igazítsa a FinGPT a fedezeti részvényszámot a korlát "
                "feletti normál zónában (alapérték: 0,35)."
            ),
        )
    with c4:
        balanced_beta = st.slider(
            label="Korlátközeli csillapítás (β, Super-delta):",
            min_value=HEDGE_BETA_MIN,
            max_value=HEDGE_BETA_MAX,
            value=DEFAULT_CLIFF_DAMPENING_BETA,
            step=HEDGE_BETA_STEP,
            format="%.2f",
            help=(
                "Mennyire fogja vissza a hirtelen fedezeti ugrásokat közvetlenül "
                "a korlát közelében."
            ),
        )

    alpha_scale = balanced_alpha / DEFAULT_PRE_HEDGE_ALPHA
    beta_scale = balanced_beta / DEFAULT_CLIFF_DAMPENING_BETA

    use_rich_signals = st.checkbox(
        label=RICH_SIGNALS_CHECKBOX_LABEL,
        value=False,
        key="hedging_use_rich_signals",
        help=RICH_SIGNALS_CHECKBOX_HELP,
    )

    assets_data = [
        catalog.load_asset_dataset(u.ticker) for u in selected_brc.underlyings
    ]

    with st.spinner("Fedezési stratégiák szimulálása..."):
        summaries = run_five_strategy_hedging_suite(
            contract=selected_brc,
            assets_data=assets_data,
            transaction_cost_bps=float(tc_bps),
            alpha_scale=float(alpha_scale),
            beta_scale=float(beta_scale),
            valuation_end_date=selected_brc.final_fixing_date,
            use_rich_signals=use_rich_signals,
        )

    run_meta = st.session_state.get("hedging_metadata_cache", {}).get(
        selected_brc.isin, {}
    )
    early_call_str: Optional[str] = run_meta.get("early_call_date")

    bs_sum = summaries[STRATEGY_BS_LABEL]
    bal_sum = summaries[STRATEGY_FINGPT_BAL_LABEL]
    unhedged_sum = summaries[STRATEGY_UNHEDGED_LABEL]

    pnl_diff_usd = bal_sum.terminal_hedging_pnl_usd - bs_sum.terminal_hedging_pnl_usd
    vol_diff_usd = bal_sum.pnl_volatility_usd - bs_sum.pnl_volatility_usd
    dd_diff_usd = bal_sum.max_drawdown_usd - bs_sum.max_drawdown_usd
    bs_vs_unhedged_usd = (
        bs_sum.terminal_hedging_pnl_usd - unhedged_sum.terminal_hedging_pnl_usd
    )

    bal_regimes = [r.active_regime for r in bal_sum.daily_records]
    cliff_days = sum(1 for reg in bal_regimes if reg == REGIME_SUPER_DELTA_CLIFF)
    knock_days = sum(1 for reg in bal_regimes if reg == REGIME_KNOCKED_IN)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        label="Klasszikus BS végső PnL",
        value=f"${bs_sum.terminal_hedging_pnl_usd:+.2f}",
        delta=format_signed_usd_delta(bs_vs_unhedged_usd, "vs. fedezetlen"),
        help=f"Összes BS tranzakciós költség: ${bs_sum.total_transaction_costs_usd:.2f}",
    )
    k2.metric(
        label="FinGPT kiegyensúlyozott PnL",
        value=f"${bal_sum.terminal_hedging_pnl_usd:+.2f}",
        delta=format_signed_usd_delta(pnl_diff_usd, "vs. klasszikus BS"),
    )
    k3.metric(
        label="Évesített PnL-volatilitás (kiegy.)",
        value=f"${bal_sum.pnl_volatility_usd:.2f}",
        delta=format_signed_usd_delta(
            vol_diff_usd, f"vs. BS ({bs_sum.pnl_volatility_usd:.2f} USD)"
        ),
        delta_color="inverse",
    )
    k4.metric(
        label="Legnagyobb visszaesés (Max DD)",
        value=f"${bal_sum.max_drawdown_usd:.2f}",
        delta=format_signed_usd_delta(
            dd_diff_usd, f"vs. BS ({bs_sum.max_drawdown_usd:.2f} USD)"
        ),
    )
    k5.metric(
        label="Super-delta / knock-in napok",
        value=f"{cliff_days} / {knock_days} nap",
    )

    pnl_fig = build_hedging_pnl_comparison_chart(
        summaries=summaries,
        isin_code=selected_brc.isin,
        early_call_date=early_call_str,
    )
    st.plotly_chart(pnl_fig, use_container_width=True)

    ch_col1, ch_col2 = st.columns([1.25, 1.0])
    with ch_col1:
        shares_fig = build_shares_and_sentiment_chart(
            summaries=summaries,
            contract=selected_brc,
        )
        st.plotly_chart(shares_fig, use_container_width=True)

    with ch_col2:
        tc_fig = build_transaction_cost_chart(summaries=summaries)
        st.plotly_chart(tc_fig, use_container_width=True)

    st.markdown("#### Az 5 fedezési stratégia összehasonlítása")
    table_rows = []
    nom = selected_brc.nominal_value
    for label, s in summaries.items():
        table_rows.append(
            {
                "Fedezési stratégia": label,
                "Végső nettó PnL ($)": f"${s.terminal_hedging_pnl_usd:+.2f}",
                "Végső nettó PnL (%)": (
                    f"{(s.terminal_hedging_pnl_usd / nom) * PERCENT_MULTIPLIER:+.2f}%"
                ),
                "Évesített PnL-volatilitás ($)": f"${s.pnl_volatility_usd:.2f}",
                "Max. drawdown ($)": f"${s.max_drawdown_usd:.2f}",
                "Tranzakciós költség ($)": f"${s.total_transaction_costs_usd:.2f}",
                "Forgalom (kötött részvény)": f"{s.total_shares_traded:.2f} db",
                "Korlát áttörve": "Igen (knock-in)" if s.barrier_breached else "Nem",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    with st.expander(
        "Napi fedezési auditnapló (DailyHedgingStepRecord — FinGPT kiegyensúlyozott)"
    ):
        audit_df = pd.DataFrame(
            [
                {
                    "Dátum": r.date,
                    "Árfolyam ($)": round(r.spot_price, 2),
                    "Kezdeti árhoz képest (%)": round(r.moneyness_pct, 2),
                    "BRC elméleti érték ($)": round(r.brc_fair_value_usd, 2),
                    "DIP-opció ($)": round(r.dip_asset_usd, 2),
                    "Napi hírszentiment": round(r.raw_sentiment, 3),
                    "Simított szentiment (EMA)": round(r.smoothed_sentiment, 3),
                    "Piaci zóna": REGIME_LABELS_HU.get(
                        r.active_regime, r.active_regime
                    ),
                    "Célrészvény (db)": round(r.target_shares, 3),
                    "Kereskedett részvény (db)": round(r.traded_shares, 3),
                    "Napi TC ($)": round(r.transaction_cost_usd, 3),
                    "Nettó fedezési PnL ($)": round(r.net_hedging_pnl_usd, 2),
                }
                for r in bal_sum.daily_records
            ]
        )
        st.dataframe(audit_df, use_container_width=True, hide_index=True)


def main() -> None:
    """Entry point that configures the Streamlit page, sidebar, and four tabs."""
    st.set_page_config(
        page_title=APP_TITLE,
        layout="wide",
    )
    inject_global_ui_css()
    ensure_session_state_initialized()
    catalog, theta_service = initialize_services()

    with st.sidebar:
        st.title("Szimulációs óra")
        simulation_date = st.date_input(
            label="Kibocsátási dátum:",
            value=DEFAULT_SIMULATION_DATE,
            min_value=MIN_SIMULATION_DATE,
            max_value=MAX_SIMULATION_DATE,
        )
        st.divider()

        is_theta_up = theta_service.check_terminal_online()
        if is_theta_up:
            st.success("**ThetaData API: online**")
        else:
            st.warning(
                "**ThetaData API: offline**\n\n"
                "Élő opciós adatok nélkül a rendszer a beépített "
                "volatilitási közelítést használja."
            )
        if st.button(
            "ThetaData kapcsolat újraellenőrzése", use_container_width=True
        ):
            theta_service.check_terminal_online(force_recheck=True)
            st.rerun()

        st.divider()
        st.metric(
            label="Aktív portfólió mérete",
            value=f"{len(st.session_state['issued_portfolio'])} db BRC",
        )
        st.write(
            "**Kiválasztott részvények:**",
            ", ".join(st.session_state["selected_tickers"]),
        )

    st.title(APP_TITLE)

    tab_issue, tab_lifecycle, tab_hedging, tab_portfolio = st.tabs(
        [
            "1. Kibocsátás és strukturálás (30 részvény)",
            "2. BRC-életciklus és görögök",
            "3. Fedezési stratégiák (BS vs. FinGPT)",
            "4. Teljes portfóliókönyv",
        ]
    )

    with tab_issue:
        render_issuance_workspace(
            catalog=catalog,
            theta_service=theta_service,
            simulation_date=simulation_date,
        )

    with tab_lifecycle:
        render_lifecycle_workspace(
            catalog=catalog,
            theta_service=theta_service,
        )

    with tab_hedging:
        render_hedging_workspace(
            catalog=catalog,
            theta_service=theta_service,
        )

    with tab_portfolio:
        render_portfolio_overview_tab(
            catalog=catalog,
            theta_service=theta_service,
        )


if __name__ == "__main__":
    main()