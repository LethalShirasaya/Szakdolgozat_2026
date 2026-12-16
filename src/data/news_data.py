"""
Module: src.data.news_data
Description: Streams 2022-2025 financial news headlines from Hugging Face for
             the 30 universe stocks, aligns dates to avoid look-ahead bias,
             scores headlines with LocalFinGPTAnalyzer, and caches results in
             Parquet files.
"""

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from src.data.market_data import CACHE_DIRECTORY_PATH
from src.data.universe import UNIVERSE_BY_TICKER
from src.hedging.sentiment_engine import (
    NEUTRAL_SENTIMENT_SCORE,
    SENTIMENT_LABEL_SCORES,
)
from src.services.sentiment_service import LocalFinGPTAnalyzer

logger = logging.getLogger(__name__)

# Hugging Face dataset repositories and authentication settings
HF_NEWS_REPO_ID = "Brianferrell787/financial-news-multisource"
HF_TOKEN_ENV_VARS: Sequence[str] = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN")
DEFAULT_ENV_FILE_PATH = Path(".env")

# Main subsets covering 2022-2025 US stock news
TARGET_HF_SUBSETS: Sequence[str] = (
    "fnspid_news",
    "yahoo_finance_articles",
    "sp500_daily_headlines",
    "yahoo_finance_felixdrinkall",
    "finsen_us_2007_2023",
)

# Supplemental subsets used to fill 2024 gaps without re-streaming FNSPID
SUPPLEMENTAL_2024_HF_SUBSETS: Sequence[str] = (
    "nyt_articles_2000_present",
    "reddit_finance_sp500",
)

# Supplemental public Hugging Face datasets for 2024 and late-2025 coverage
HF_2024_NEWS_REPO_ID = "m-ric/financial-news-2024"
HF_DEFEATBETA_STOCK_NEWS_PATH = (
    "datasets/defeatbeta/yahoo-finance-data/data/US/stock_news.parquet"
)
DEFEATBETA_SELECTED_COLUMNS: Tuple[str, ...] = (
    "symbol",
    "title",
    "publisher",
    "report_date",
)
MRIC_2024_START_DATE = "2024-01-01"
MRIC_2024_END_DATE = "2024-12-31"
DEFEATBETA_2025_START_DATE = "2025-01-01"
DEFAULT_SUPPLEMENTAL_END_DATE = "2025-12-31"

CONTENT_LEAD_CHAR_LIMIT = 800
EXCHANGE_TICKER_PATTERN = re.compile(
    r"\((?:NASDAQ|NYSE|AMEX)\s*:\s*([A-Z][A-Z0-9.\-]{0,5})\)"
)

# Uppercase tickers that do not collide with common English words
UNAMBIGUOUS_UPPERCASE_TICKERS: Set[str] = {
    "AAPL", "ABBV", "AMD", "AMZN", "AVGO", "CRM", "CVX",
    "GOOGL", "JNJ", "JPM", "LLY", "MSFT", "NFLX", "NVDA",
    "TSLA", "UNH", "WMT", "XOM",
}

MATCH_TYPE_PRIORITY: Dict[str, int] = {
    "tagged": 0,
    "keyword": 1,
    "reddit": 2,
}

# Market close cutoff, headline limits, and scoring constants
US_EASTERN_TZ_NAME = "America/New_York"
FALLBACK_EST_OFFSET_HOURS = -5
MARKET_CLOSE_HOUR_ET = 16
NEXT_DAY_OFFSET = 1
DEFAULT_MAX_DAILY_HEADLINES = 5
MAX_HEADLINE_CHAR_LENGTH = 240
NEUTRAL_DILUTION_WEIGHT = 0.25
SCORE_ROUND_DECIMALS = 4
YEAR_PREFIX_LENGTH = 4
PROGRESS_LOG_INTERVAL = 250_000
SCORING_LOG_INTERVAL = 100
METADATA_TEXT_SNIPPET_LENGTH = 500

RAW_NEWS_COLUMNS: Sequence[str] = (
    "ticker",
    "created_at_utc",
    "effective_date",
    "headline",
    "source",
    "match_type",
)

# Maps alternative ticker spellings to our 30-stock universe symbols
TICKER_ALIAS_MAP: Dict[str, str] = {
    "BRK.B": "BRK-B",
    "BRKB": "BRK-B",
    "GOOG": "GOOGL",
    "FB": "META",
}

# Maps underscored company tags (such as Reddit stock tags) to tickers
COMPANY_TAG_ALIAS_MAP: Dict[str, str] = {
    "APPLE": "AAPL",
    "ABBVIE": "ABBV",
    "AMD": "AMD",
    "AMAZON": "AMZN",
    "BROADCOM": "AVGO",
    "BANK_OF_AMERICA": "BAC",
    "BERKSHIRE_HATHAWAY": "BRK-B",
    "COSTCO": "COST",
    "SALESFORCE": "CRM",
    "CHEVRON": "CVX",
    "DISNEY": "DIS",
    "WALT_DISNEY": "DIS",
    "ALPHABET": "GOOGL",
    "GOOGLE": "GOOGL",
    "HOME_DEPOT": "HD",
    "JOHNSON_JOHNSON": "JNJ",
    "JOHNSON_AND_JOHNSON": "JNJ",
    "JPMORGAN": "JPM",
    "JPMORGAN_CHASE": "JPM",
    "COCA_COLA": "KO",
    "ELI_LILLY": "LLY",
    "MASTERCARD": "MA",
    "META": "META",
    "META_PLATFORMS": "META",
    "FACEBOOK": "META",
    "MERCK": "MRK",
    "MICROSOFT": "MSFT",
    "NETFLIX": "NFLX",
    "NVIDIA": "NVDA",
    "PEPSICO": "PEP",
    "PROCTER_GAMBLE": "PG",
    "PROCTER_AND_GAMBLE": "PG",
    "TESLA": "TSLA",
    "UNITEDHEALTH": "UNH",
    "UNITEDHEALTH_GROUP": "UNH",
    "VISA": "V",
    "WALMART": "WMT",
    "EXXON": "XOM",
    "EXXONMOBIL": "XOM",
    "EXXON_MOBIL": "XOM",
}

# Unambiguous company names for matching articles that lack explicit ticker tags
CUSTOM_COMPANY_PATTERNS: Dict[str, Sequence[str]] = {
    "AAPL": ("Apple",),
    "ABBV": ("AbbVie",),
    "AMD": ("Advanced Micro Devices", "AMD"),
    "AMZN": ("Amazon",),
    "AVGO": ("Broadcom",),
    "BAC": ("Bank of America",),
    "BRK-B": ("Berkshire Hathaway",),
    "COST": ("Costco",),
    "CRM": ("Salesforce",),
    "CVX": ("Chevron",),
    "DIS": ("Walt Disney", "Disney"),
    "GOOGL": ("Alphabet", "Google"),
    "HD": ("Home Depot",),
    "JNJ": ("Johnson & Johnson",),
    "JPM": ("JPMorgan", "JP Morgan"),
    "KO": ("Coca-Cola",),
    "LLY": ("Eli Lilly",),
    "MA": ("Mastercard",),
    "META": ("Meta Platforms",),
    "MRK": ("Merck",),
    "MSFT": ("Microsoft",),
    "NFLX": ("Netflix",),
    "NVDA": ("Nvidia", "NVIDIA"),
    "PEP": ("PepsiCo",),
    "PG": ("Procter & Gamble",),
    "TSLA": ("Tesla",),
    "UNH": ("UnitedHealth",),
    "V": ("Visa Inc", "Visa's"),
    "WMT": ("Walmart",),
    "XOM": ("ExxonMobil", "Exxon Mobil", "Exxon"),
}

TICKER_EXTRA_KEYS: Sequence[str] = (
    "stocks",
    "stock",
    "tickers",
    "ticker",
    "symbols",
    "symbol",
)
TITLE_EXTRA_KEYS: Sequence[str] = ("title", "headline")
SOURCE_EXTRA_KEYS: Sequence[str] = ("publisher", "source", "dataset")


@dataclass(frozen=True)
class DailyNewsSentimentReport:
    """
    Stores one day's scored headlines, FinGPT labels, and aggregated sentiment.

    Why: Keeping both the final score and the underlying headlines makes it
    easy to inspect why a specific day received a positive or negative signal.
    """

    ticker: str
    target_date: str
    headline_count: int
    positive_count: int
    negative_count: int
    neutral_count: int
    mean_sentiment_score: float
    headlines: List[str]
    labels: List[str]


def load_hf_token(env_path: Path = DEFAULT_ENV_FILE_PATH) -> str:
    """
    Reads the Hugging Face token from environment variables or a local .env file.

    Why: Keeps personal access tokens out of version-controlled Python files.
    """
    file_vars: Dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            file_vars[key.strip()] = val.strip().strip('"').strip("'")

    for var_name in HF_TOKEN_ENV_VARS:
        candidate = os.environ.get(var_name) or file_vars.get(var_name)
        if candidate:
            return candidate

    raise EnvironmentError(
        "Missing Hugging Face token. Set HF_TOKEN in your environment or .env "
        "file after accepting access terms on Hugging Face."
    )


def _resolve_eastern_timezone():
    """Returns US/Eastern tzinfo, falling back to fixed UTC-5 if tzdata is missing."""
    try:
        return ZoneInfo(US_EASTERN_TZ_NAME)
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=FALLBACK_EST_OFFSET_HOURS))


def _parse_iso_datetime_utc(raw_value: object) -> Optional[datetime]:
    """Parses ISO strings, datetime objects, or pandas timestamps into UTC."""
    if raw_value is None:
        return None
    if isinstance(raw_value, datetime):
        dt = raw_value
    elif isinstance(raw_value, date):
        dt = datetime(
            raw_value.year, raw_value.month, raw_value.day, tzinfo=timezone.utc
        )
    else:
        text = str(raw_value).strip()
        if not text:
            return None
        normalized = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError:
            try:
                dt = pd.to_datetime(text, utc=True).to_pydatetime()
            except Exception:
                return None

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_causal_effective_date(
    raw_date: object,
    extra_fields: Dict[str, object],
) -> Optional[Tuple[str, str]]:
    """
    Converts a row's timestamp into UTC and the causal US trading date.

    Why: Articles published at or after the 16:00 ET market close are shifted
    to the next day so hedging decisions never use future news.
    """
    time_precision = str(extra_fields.get("time_precision", "")).lower()
    if time_precision == "day" and extra_fields.get("date_trading"):
        dt_trading = _parse_iso_datetime_utc(extra_fields["date_trading"])
        if dt_trading is not None:
            dt_et = dt_trading.astimezone(_resolve_eastern_timezone())
            return (
                dt_trading.strftime("%Y-%m-%dT%H:%M:%SZ"),
                dt_et.date().strftime("%Y-%m-%d"),
            )

    dt_utc = _parse_iso_datetime_utc(raw_date)
    if dt_utc is None:
        return None

    dt_et = dt_utc.astimezone(_resolve_eastern_timezone())
    effective_date = dt_et.date()
    if time_precision != "day" and dt_et.hour >= MARKET_CLOSE_HOUR_ET:
        effective_date = effective_date + timedelta(days=NEXT_DAY_OFFSET)

    return (
        dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        effective_date.strftime("%Y-%m-%d"),
    )


def _extract_clean_headline(
    raw_text: object,
    extra_fields: Dict[str, object],
) -> str:
    """
    Extracts a short, single-line headline suitable for FinGPT scoring.

    Why: Some datasets store full article text; using the explicit title or first
    line keeps the prompt concise and within FinGPT's context limit.
    """
    for key in TITLE_EXTRA_KEYS:
        candidate = extra_fields.get(key)
        if candidate and str(candidate).strip():
            text = str(candidate).strip()
            return re.sub(r"\s+", " ", text)[:MAX_HEADLINE_CHAR_LENGTH]

    if raw_text is None:
        return ""
    stripped = str(raw_text).strip()
    first_line = stripped.splitlines()[0] if stripped else ""
    cleaned = re.sub(r"\s+", " ", first_line).strip()
    return cleaned[:MAX_HEADLINE_CHAR_LENGTH]


def _normalize_symbol(raw_symbol: str) -> str:
    """Cleans exchange prefixes, '$' signs, and share-class ticker variants."""
    sym = raw_symbol.upper().strip().lstrip("$")
    if ":" in sym:
        sym = sym.rsplit(":", 1)[-1].strip()
    return TICKER_ALIAS_MAP.get(sym, sym)


def _extract_tagged_tickers(
    extra_fields: Dict[str, object],
    target_set: Set[str],
    company_matchers: Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]],
) -> Tuple[List[str], bool]:
    """
    Reads tickers from metadata tag fields (such as 'stocks' or 'keywords_norm').

    Why: Different subsets store tags either as ticker symbols or as underscored
    company names, so handling both formats avoids missing valid matches.
    """
    found_any_tag_field = False
    matched: List[str] = []

    for key in TICKER_EXTRA_KEYS:
        val = extra_fields.get(key)
        if val is None or val == "" or val == []:
            continue
        found_any_tag_field = True

        tokens: Iterable[str]
        if isinstance(val, (list, tuple, set)):
            tokens = [str(item) for item in val]
        else:
            tokens = re.split(r"[,;\s|]+", str(val))

        for raw_tok in tokens:
            cleaned = raw_tok.strip()
            if not cleaned:
                continue

            norm_sym = _normalize_symbol(cleaned)
            if norm_sym in target_set:
                if norm_sym not in matched:
                    matched.append(norm_sym)
                continue

            tag_key = re.sub(r"[\s\-&]+", "_", cleaned.upper()).strip("_")
            alias_sym = COMPANY_TAG_ALIAS_MAP.get(tag_key)
            if alias_sym and alias_sym in target_set:
                if alias_sym not in matched:
                    matched.append(alias_sym)
                continue

            spaced_tag = cleaned.replace("_", " ")
            for sym in _match_headline_to_tickers(spaced_tag, company_matchers):
                if sym not in matched:
                    matched.append(sym)

    nyt_keywords = extra_fields.get("keywords_norm")
    if isinstance(nyt_keywords, (list, tuple)) and nyt_keywords:
        joined_kw = " | ".join(str(kw) for kw in nyt_keywords)
        for sym in _match_headline_to_tickers(joined_kw, company_matchers):
            if sym not in matched:
                matched.append(sym)

    return matched, found_any_tag_field


def _compile_company_matchers(
    target_tickers: Sequence[str],
) -> Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]]:
    """
    Compiles regex patterns for company names and unambiguous uppercase tickers.

    Why: Short tickers like 'V' or 'MA' would cause false matches in plain text,
    so they are matched only via company name or '$TICKER'.
    """
    matchers: Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]] = {}
    for symbol in target_tickers:
        phrases = list(CUSTOM_COMPANY_PATTERNS.get(symbol, ()))
        if not phrases:
            meta = UNIVERSE_BY_TICKER.get(symbol)
            if meta is not None:
                phrases.append(meta.company_name.split()[0])
            else:
                phrases.append(symbol)

        escaped = [re.escape(p) for p in phrases if p]
        escaped.append(rf"\${re.escape(symbol)}")
        ci_pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)",
            flags=re.IGNORECASE,
        )

        cs_pattern: Optional[re.Pattern] = None
        if symbol in UNAMBIGUOUS_UPPERCASE_TICKERS:
            cs_pattern = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)")

        matchers[symbol] = (ci_pattern, cs_pattern)
    return matchers


def _match_headline_to_tickers(
    headline: str,
    matchers: Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]],
) -> List[str]:
    """Returns all universe tickers matched in a text snippet."""
    matched: List[str] = []
    for sym, (ci_pat, cs_pat) in matchers.items():
        if ci_pat.search(headline) or (cs_pat is not None and cs_pat.search(headline)):
            matched.append(sym)
    return matched


def _shift_day_level_date(raw_date: object) -> Optional[Tuple[str, str]]:
    """
    Moves a date-only publication timestamp forward by one calendar day.

    Why: Without an exact publication hour, an article could have been released
    after market close; shifting by one day prevents look-ahead bias.
    """
    dt_utc = _parse_iso_datetime_utc(raw_date)
    if dt_utc is None:
        return None
    pub_date = dt_utc.date()
    effective_date = pub_date + timedelta(days=NEXT_DAY_OFFSET)
    return (
        f"{pub_date.strftime('%Y-%m-%d')}T00:00:00Z",
        effective_date.strftime("%Y-%m-%d"),
    )


def _extract_exchange_tickers(
    text_snippet: str,
    target_set: Set[str],
) -> List[str]:
    """
    Finds exchange-tagged tickers such as '(NASDAQ: NVDA)' in an article lead.

    Why: Looking only at the beginning of the article avoids picking up unrelated
    stocks mentioned at the end of commentary pieces.
    """
    matched: List[str] = []
    for raw_sym in EXCHANGE_TICKER_PATTERN.findall(text_snippet):
        norm = _normalize_symbol(raw_sym)
        if norm in target_set and norm not in matched:
            matched.append(norm)
    return matched


def _is_year_within_bounds(raw_date: object, min_year: int, max_year: int) -> bool:
    """Quickly checks whether a row's year is near the requested date range."""
    if isinstance(raw_date, str) and len(raw_date) >= YEAR_PREFIX_LENGTH:
        prefix = raw_date[:YEAR_PREFIX_LENGTH]
        if prefix.isdigit():
            yr = int(prefix)
            return min_year <= yr <= max_year
    elif isinstance(raw_date, (datetime, date)):
        return min_year <= raw_date.year <= max_year
    return True


def _parse_extra_fields(raw_extra: object) -> Dict[str, object]:
    """Safely converts a row's extra_fields column into a dictionary."""
    if isinstance(raw_extra, dict):
        return raw_extra
    if isinstance(raw_extra, str) and raw_extra.strip():
        try:
            parsed = json.loads(raw_extra)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _match_row_tickers(
    subset_name: str,
    raw_text: object,
    headline: str,
    extra_fields: Dict[str, object],
    target_set: Set[str],
    company_matchers: Dict[str, Tuple[re.Pattern, Optional[re.Pattern]]],
) -> Tuple[List[str], str]:
    """
    Determines matching tickers and match_type ('tagged', 'keyword', or 'reddit').

    Why: Uses explicit metadata tags first and falls back to headline/snippet
    keyword matching for subsets that do not carry ticker tags.
    """
    matched_tickers, has_tag_field = _extract_tagged_tickers(
        extra_fields=extra_fields,
        target_set=target_set,
        company_matchers=company_matchers,
    )
    subset_lower = subset_name.lower()
    is_reddit_subset = "reddit" in subset_lower
    is_nyt_subset = "nyt" in subset_lower
    match_type = "reddit" if is_reddit_subset else "tagged"

    if not matched_tickers and (
        not has_tag_field or is_reddit_subset or is_nyt_subset
    ):
        search_text = (
            str(raw_text or "")[:METADATA_TEXT_SNIPPET_LENGTH]
            if is_nyt_subset
            else headline
        )
        matched_tickers = _match_headline_to_tickers(
            headline=search_text,
            matchers=company_matchers,
        )
        match_type = "reddit" if is_reddit_subset else "keyword"

    return matched_tickers, match_type


def fetch_mric_2024_articles(
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
    hf_token: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Loads m-ric/financial-news-2024 and maps headlines to the target stocks.

    Why: Supplements 2024 news coverage with formal financial articles that
    include exchange tags in the lead text.
    """
    from datasets import load_dataset

    target_tickers = sorted({t.upper().strip() for t in tickers})
    target_set = set(target_tickers)
    company_matchers = _compile_company_matchers(target_tickers)

    dataset = load_dataset(HF_2024_NEWS_REPO_ID, split="train", token=hf_token)
    collected: Dict[str, List[Dict[str, object]]] = {t: [] for t in target_tickers}

    for row in dataset:
        title = re.sub(r"\s+", " ", str(row.get("title") or "")).strip()
        if not title:
            continue

        date_pair = _shift_day_level_date(row.get("date"))
        if date_pair is None:
            continue

        created_at_utc, effective_date = date_pair
        if effective_date < start_date or effective_date > end_date:
            continue

        lead_content = str(row.get("content") or "")[:CONTENT_LEAD_CHAR_LIMIT]
        tagged_syms = _extract_exchange_tickers(lead_content, target_set)
        title_syms = _match_headline_to_tickers(title, company_matchers)

        matched_map: Dict[str, str] = {sym: "keyword" for sym in title_syms}
        for sym in tagged_syms:
            matched_map[sym] = "tagged"

        clean_title = title[:MAX_HEADLINE_CHAR_LENGTH]
        for sym, match_type in matched_map.items():
            collected[sym].append(
                {
                    "ticker": sym,
                    "created_at_utc": created_at_utc,
                    "effective_date": effective_date,
                    "headline": clean_title,
                    "source": HF_2024_NEWS_REPO_ID,
                    "match_type": match_type,
                }
            )

    result: Dict[str, pd.DataFrame] = {}
    for sym, rows in collected.items():
        if not rows:
            result[sym] = pd.DataFrame(columns=RAW_NEWS_COLUMNS)
            continue
        df = pd.DataFrame(rows, columns=RAW_NEWS_COLUMNS)
        result[sym] = (
            df.drop_duplicates(subset=["effective_date", "headline"])
            .sort_values(by=["effective_date", "created_at_utc"])
            .reset_index(drop=True)
        )
    return result


def fetch_defeatbeta_2025_articles(
    tickers: Sequence[str],
    start_date: str,
    end_date: str,
    hf_token: Optional[str] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Reads headline metadata from defeatbeta/yahoo-finance-data stock_news.parquet.

    Why: Selecting only four metadata columns skips full article bodies and fills
    late-2025 news coverage quickly.
    """
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    target_tickers = sorted({t.upper().strip() for t in tickers})
    target_set = set(target_tickers)

    fs = HfFileSystem(token=hf_token)
    with fs.open(HF_DEFEATBETA_STOCK_NEWS_PATH, "rb") as handle:
        table = pq.read_table(handle, columns=list(DEFEATBETA_SELECTED_COLUMNS))

    df = table.to_pandas()
    df["ticker"] = df["symbol"].astype(str).map(_normalize_symbol)
    df = df[df["ticker"].isin(target_set)].copy()

    if df.empty:
        return {t: pd.DataFrame(columns=RAW_NEWS_COLUMNS) for t in target_tickers}

    df["headline"] = (
        df["title"]
        .astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.slice(0, MAX_HEADLINE_CHAR_LENGTH)
    )
    df = df[df["headline"] != ""].drop_duplicates(
        subset=["ticker", "report_date", "headline"]
    )

    pub_dates = pd.to_datetime(df["report_date"], errors="coerce")
    valid_mask = pub_dates.notna()
    df = df.loc[valid_mask].copy()
    pub_dates = pub_dates.loc[valid_mask]

    df["created_at_utc"] = pub_dates.dt.strftime("%Y-%m-%dT00:00:00Z")
    df["effective_date"] = (
        pub_dates + pd.Timedelta(days=NEXT_DAY_OFFSET)
    ).dt.strftime("%Y-%m-%d")
    df["source"] = (
        df["publisher"].fillna("Yahoo Finance").astype(str).str.strip()
    )
    df["match_type"] = "tagged"

    df = df[
        (df["effective_date"] >= start_date) & (df["effective_date"] <= end_date)
    ]

    result: Dict[str, pd.DataFrame] = {}
    for sym in target_tickers:
        sub = df[df["ticker"] == sym][list(RAW_NEWS_COLUMNS)]
        if sub.empty:
            result[sym] = pd.DataFrame(columns=RAW_NEWS_COLUMNS)
        else:
            result[sym] = (
                sub.drop_duplicates(subset=["effective_date", "headline"])
                .sort_values(by=["effective_date", "created_at_utc"])
                .reset_index(drop=True)
            )
    return result


class HuggingFaceNewsClient:
    """
    Streams Parquet shards from Hugging Face and filters all target stocks in one pass.

    Why: Streaming avoids downloading huge full archives to disk while collecting
    2022-2025 headlines for all 30 stocks at once.
    """

    def __init__(
        self,
        repo_id: str = HF_NEWS_REPO_ID,
        subsets: Sequence[str] = TARGET_HF_SUBSETS,
        hf_token: Optional[str] = None,
    ) -> None:
        self._repo_id = repo_id
        self._subsets = tuple(subsets)
        self._token = hf_token or load_hf_token()

    def discover_subset_parquet_files(self) -> Dict[str, List[str]]:
        """
        Finds the current Parquet file paths for each configured subset on Hugging Face.

        Why: Discovering filenames dynamically avoids breaking if shards are renamed.
        """
        from huggingface_hub import HfApi

        api = HfApi(token=self._token)
        all_files = api.list_repo_files(
            repo_id=self._repo_id,
            repo_type="dataset",
        )
        parquet_files = [f for f in all_files if f.endswith(".parquet")]

        subset_map: Dict[str, List[str]] = {}
        for subset in self._subsets:
            matched = sorted(
                f for f in parquet_files if f"/{subset}/" in f"/{f}"
            )
            if matched:
                subset_map[subset] = matched

        return subset_map

    def stream_articles_for_tickers(
        self,
        tickers: Sequence[str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Streams the selected Hugging Face subsets once and groups rows by ticker.

        Why: Filtering all 30 stocks together avoids repeating the download 30 times.
        """
        from datasets import load_dataset

        target_tickers = sorted({t.upper().strip() for t in tickers})
        target_set = set(target_tickers)
        company_matchers = _compile_company_matchers(target_tickers)

        min_year = int(start_date[:YEAR_PREFIX_LENGTH]) - 1
        max_year = int(end_date[:YEAR_PREFIX_LENGTH]) + 1

        subset_files = self.discover_subset_parquet_files()
        if not subset_files:
            raise RuntimeError(
                f"No matching Parquet files found for subsets {self._subsets} in "
                f"{self._repo_id}. Verify access approval and HF_TOKEN."
            )

        collected: Dict[str, List[Dict[str, object]]] = {t: [] for t in target_tickers}

        for subset_name, files in subset_files.items():
            logger.info(
                "Streaming HF subset '%s' (%d Parquet shard(s))...",
                subset_name,
                len(files),
            )
            dataset = load_dataset(
                self._repo_id,
                data_files=files,
                split="train",
                streaming=True,
                token=self._token,
            )

            scanned = 0
            kept = 0
            for row in dataset:
                scanned += 1
                if scanned % PROGRESS_LOG_INTERVAL == 0:
                    logger.info(
                        "[%s] scanned %d rows | matched %d...",
                        subset_name,
                        scanned,
                        kept,
                    )

                raw_date = row.get("date")
                if raw_date is None or not _is_year_within_bounds(
                    raw_date, min_year, max_year
                ):
                    continue

                extra_fields = _parse_extra_fields(row.get("extra_fields"))
                date_pair = resolve_causal_effective_date(raw_date, extra_fields)
                if date_pair is None:
                    continue

                created_at_utc, effective_date = date_pair
                if effective_date < start_date or effective_date > end_date:
                    continue

                headline = _extract_clean_headline(row.get("text"), extra_fields)
                if not headline:
                    continue

                matched_tickers, match_type = _match_row_tickers(
                    subset_name=subset_name,
                    raw_text=row.get("text"),
                    headline=headline,
                    extra_fields=extra_fields,
                    target_set=target_set,
                    company_matchers=company_matchers,
                )
                if not matched_tickers:
                    continue

                source_name = next(
                    (
                        str(extra_fields[k]).strip()
                        for k in SOURCE_EXTRA_KEYS
                        if extra_fields.get(k)
                    ),
                    subset_name,
                )

                for sym in matched_tickers:
                    collected[sym].append(
                        {
                            "ticker": sym,
                            "created_at_utc": created_at_utc,
                            "effective_date": effective_date,
                            "headline": headline,
                            "source": source_name,
                            "match_type": match_type,
                        }
                    )
                    kept += 1

            logger.info(
                "Finished '%s': scanned %d rows, matched %d ticker hits.",
                subset_name,
                scanned,
                kept,
            )

        result_frames: Dict[str, pd.DataFrame] = {}
        for sym, rows in collected.items():
            if not rows:
                result_frames[sym] = pd.DataFrame(columns=RAW_NEWS_COLUMNS)
                continue
            df = pd.DataFrame(rows, columns=RAW_NEWS_COLUMNS)
            df = df.drop_duplicates(subset=["effective_date", "headline"])
            result_frames[sym] = df.sort_values(
                by=["effective_date", "created_at_utc"]
            ).reset_index(drop=True)

        return result_frames


class HistoricalNewsProvider:
    """
    Manages raw headline Parquet caches and local FinGPT daily sentiment scoring.

    Why: Separates one-time news downloading from resumable FinGPT scoring so
    app.py and backtests can read precomputed scores instantly.
    """

    def __init__(
        self,
        analyzer: Optional[LocalFinGPTAnalyzer] = None,
        client: Optional[HuggingFaceNewsClient] = None,
        cache_dir: Path = CACHE_DIRECTORY_PATH,
        max_daily_headlines: int = DEFAULT_MAX_DAILY_HEADLINES,
    ) -> None:
        if max_daily_headlines <= 0:
            raise ValueError("max_daily_headlines must be strictly positive.")

        self._analyzer = analyzer
        self._client = client
        self._cache_dir = cache_dir
        self._max_headlines = max_daily_headlines
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_raw_cache_path(self, ticker: str) -> Path:
        """Returns the Parquet path for raw Hugging Face headlines."""
        return self._cache_dir / f"{ticker.upper()}_hf_raw_news.parquet"

    def _get_cache_path(self, ticker: str) -> Path:
        """Returns the Parquet path for scored daily FinGPT sentiment."""
        return self._cache_dir / f"{ticker.upper()}_fingpt_sentiment_cache.parquet"

    def _ensure_client(self) -> HuggingFaceNewsClient:
        """Creates HuggingFaceNewsClient lazily only when downloading news."""
        if self._client is None:
            self._client = HuggingFaceNewsClient()
        return self._client

    def _ensure_analyzer(self) -> LocalFinGPTAnalyzer:
        """Loads LocalFinGPTAnalyzer lazily so cache reads do not load the LLM."""
        if self._analyzer is None:
            self._analyzer = LocalFinGPTAnalyzer()
        return self._analyzer

    def download_universe_news(
        self,
        tickers: Sequence[str],
        start_date: str,
        end_date: str,
        force_reload: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        """
        Streams and caches raw headlines for any tickers not yet saved locally.

        Why: Skips already cached stocks and downloads all missing ones together.
        """
        results: Dict[str, pd.DataFrame] = {}
        pending: List[str] = []

        for raw_sym in tickers:
            sym = raw_sym.upper().strip()
            raw_path = self._get_raw_cache_path(sym)
            if raw_path.exists() and not force_reload:
                cached = pd.read_parquet(raw_path)
                if not cached.empty:
                    results[sym] = cached
                    continue
            pending.append(sym)

        if not pending:
            return results

        streamed = self._ensure_client().stream_articles_for_tickers(
            tickers=pending,
            start_date=start_date,
            end_date=end_date,
        )
        for sym, df in streamed.items():
            if not df.empty:
                df.to_parquet(self._get_raw_cache_path(sym), index=False)
            results[sym] = df

        return results

    def _persist_merged_raw_frames(
        self,
        tickers: Sequence[str],
        incoming_map: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        """
        Merges new headline DataFrames into existing raw Parquet files without duplicates.

        Why: Keeps higher-priority formal news over Reddit posts when the same
        headline appears in more than one source.
        """
        merged_results: Dict[str, pd.DataFrame] = {}
        for raw_sym in tickers:
            sym = raw_sym.upper().strip()
            raw_path = self._get_raw_cache_path(sym)
            new_df = incoming_map.get(sym, pd.DataFrame(columns=RAW_NEWS_COLUMNS))

            existing_df = (
                pd.read_parquet(raw_path)
                if raw_path.exists()
                else pd.DataFrame(columns=RAW_NEWS_COLUMNS)
            )
            frames = [f for f in (existing_df, new_df) if not f.empty]
            if not frames:
                merged_results[sym] = pd.DataFrame(columns=RAW_NEWS_COLUMNS)
                continue

            combined = pd.concat(frames, ignore_index=True)
            combined["_prio"] = (
                combined["match_type"]
                .map(MATCH_TYPE_PRIORITY)
                .fillna(len(MATCH_TYPE_PRIORITY))
            )
            combined = (
                combined.sort_values(by=["effective_date", "_prio", "created_at_utc"])
                .drop_duplicates(subset=["effective_date", "headline"], keep="first")
                .drop(columns=["_prio"])
                .reset_index(drop=True)
            )
            combined.to_parquet(raw_path, index=False)
            merged_results[sym] = combined

        return merged_results

    def merge_subsets_into_raw_cache(
        self,
        tickers: Sequence[str],
        subsets: Sequence[str],
        start_date: str,
        end_date: str,
    ) -> Dict[str, pd.DataFrame]:
        """
        Streams extra subsets and merges them into the existing raw Parquet files.

        Why: Fills coverage gaps without re-downloading large historical subsets.
        """
        supplemental_client = HuggingFaceNewsClient(subsets=subsets)
        streamed = supplemental_client.stream_articles_for_tickers(
            tickers=tickers,
            start_date=start_date,
            end_date=end_date,
        )
        return self._persist_merged_raw_frames(
            tickers=tickers, incoming_map=streamed
        )

    def merge_supplemental_hf_datasets(
        self,
        tickers: Sequence[str],
        end_date: str = DEFAULT_SUPPLEMENTAL_END_DATE,
    ) -> Dict[str, pd.DataFrame]:
        """
        Adds 2024 m-ric articles and 2025 defeatbeta Yahoo Finance news to raw caches.

        Why: Improves 2024 and late-2025 headline coverage across all 30 stocks.
        """
        hf_token: Optional[str] = None
        try:
            hf_token = load_hf_token()
            os.environ["HF_TOKEN"] = hf_token
        except EnvironmentError:
            pass
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        logger.info("Loading '%s' for 2024 coverage...", HF_2024_NEWS_REPO_ID)
        mric_map = fetch_mric_2024_articles(
            tickers=tickers,
            start_date=MRIC_2024_START_DATE,
            end_date=MRIC_2024_END_DATE,
            hf_token=hf_token,
        )
        merged = self._persist_merged_raw_frames(
            tickers=tickers, incoming_map=mric_map
        )

        logger.info("Reading metadata from defeatbeta Yahoo Finance news (2025)...")
        try:
            defeatbeta_map = fetch_defeatbeta_2025_articles(
                tickers=tickers,
                start_date=DEFEATBETA_2025_START_DATE,
                end_date=end_date,
                hf_token=hf_token,
            )
            merged = self._persist_merged_raw_frames(
                tickers=tickers,
                incoming_map=defeatbeta_map,
            )
        except Exception as exc:
            logger.warning("Could not read defeatbeta 2025 news: %s", exc)

        return merged

    def _select_top_daily_headlines(self, day_df: pd.DataFrame) -> List[str]:
        """
        Picks up to max_daily_headlines per day, favoring formal news over Reddit.

        Why: Ranks tagged financial news first, keyword-matched articles second,
        and Reddit posts last so FinGPT scores the cleanest headlines first.
        """
        priorities = (
            day_df["match_type"]
            .map(MATCH_TYPE_PRIORITY)
            .fillna(len(MATCH_TYPE_PRIORITY))
            .astype(int)
        )
        ranked = day_df.assign(_priority=priorities).sort_values(
            by=["_priority", "created_at_utc"],
            ascending=[True, True],
        )
        return ranked["headline"].astype(str).head(self._max_headlines).tolist()

    def _build_daily_report(
        self,
        ticker: str,
        target_date: str,
        headlines: Sequence[str],
    ) -> DailyNewsSentimentReport:
        """Scores one day's headlines with FinGPT and computes the daily score."""
        if not headlines:
            return DailyNewsSentimentReport(
                ticker=ticker,
                target_date=target_date,
                headline_count=0,
                positive_count=0,
                negative_count=0,
                neutral_count=0,
                mean_sentiment_score=NEUTRAL_SENTIMENT_SCORE,
                headlines=[],
                labels=[],
            )

        analyzer = self._ensure_analyzer()
        labels: List[str] = []
        for title in headlines:
            label = analyzer.analyze_sentiment(title)
            labels.append(label if label in SENTIMENT_LABEL_SCORES else "neutral")

        pos_count = sum(1 for lbl in labels if lbl == "positive")
        neg_count = sum(1 for lbl in labels if lbl == "negative")
        neu_count = sum(1 for lbl in labels if lbl == "neutral")

        effective_denom = (
            pos_count + neg_count + (neu_count * NEUTRAL_DILUTION_WEIGHT)
        )
        mean_score = (
            float((pos_count - neg_count) / effective_denom)
            if effective_denom > 0.0
            else NEUTRAL_SENTIMENT_SCORE
        )

        return DailyNewsSentimentReport(
            ticker=ticker,
            target_date=target_date,
            headline_count=len(headlines),
            positive_count=pos_count,
            negative_count=neg_count,
            neutral_count=neu_count,
            mean_sentiment_score=round(mean_score, SCORE_ROUND_DECIMALS),
            headlines=list(headlines),
            labels=labels,
        )

    def score_ticker_history(
        self,
        ticker: str,
        force_rescore: bool = False,
    ) -> pd.DataFrame:
        """
        Scores all uncached days for a stock using LocalFinGPTAnalyzer.

        Why: Skips dates already saved in the scored cache so long scoring runs
        can be paused and resumed without losing progress.
        """
        symbol = ticker.upper().strip()
        raw_path = self._get_raw_cache_path(symbol)
        scored_path = self._get_cache_path(symbol)

        if not raw_path.exists():
            return pd.DataFrame()

        raw_df = pd.read_parquet(raw_path)
        if raw_df.empty:
            return pd.DataFrame()

        existing_scored = (
            pd.read_parquet(scored_path)
            if scored_path.exists() and not force_rescore
            else pd.DataFrame()
        )
        scored_dates = (
            set(existing_scored.index.astype(str))
            if not existing_scored.empty
            else set()
        )

        grouped = raw_df.groupby("effective_date", sort=True)
        pending_days = [
            (str(eff_date), day_df)
            for eff_date, day_df in grouped
            if str(eff_date) not in scored_dates
        ]
        if not pending_days:
            return existing_scored

        new_rows: List[Dict[str, object]] = []
        total_pending = len(pending_days)

        for idx, (eff_date, day_df) in enumerate(pending_days, start=1):
            selected = self._select_top_daily_headlines(day_df)
            report = self._build_daily_report(
                ticker=symbol,
                target_date=eff_date,
                headlines=selected,
            )
            new_rows.append(
                {
                    "date": report.target_date,
                    "ticker": report.ticker,
                    "headline_count": report.headline_count,
                    "positive_count": report.positive_count,
                    "negative_count": report.negative_count,
                    "neutral_count": report.neutral_count,
                    "mean_sentiment_score": report.mean_sentiment_score,
                    "headlines": report.headlines,
                    "labels": report.labels,
                }
            )
            if idx % SCORING_LOG_INTERVAL == 0 or idx == total_pending:
                logger.info(
                    "[%s] FinGPT scored %d/%d new days...",
                    symbol,
                    idx,
                    total_pending,
                )

        new_df = pd.DataFrame(new_rows).set_index("date")
        combined = (
            pd.concat([existing_scored, new_df])
            if not existing_scored.empty
            else new_df
        )
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        combined.to_parquet(scored_path)
        return combined

    def evaluate_daily_sentiment(
        self,
        ticker: str,
        target_date: str,
        force_reload: bool = False,
    ) -> DailyNewsSentimentReport:
        """Returns the cached daily FinGPT sentiment report for a trading date."""
        symbol = ticker.upper().strip()
        cache_path = self._get_cache_path(symbol)

        if cache_path.exists() and not force_reload:
            cached_df = pd.read_parquet(cache_path)
            if target_date in cached_df.index:
                row = cached_df.loc[target_date]
                return DailyNewsSentimentReport(
                    ticker=symbol,
                    target_date=target_date,
                    headline_count=int(row["headline_count"]),
                    positive_count=int(row["positive_count"]),
                    negative_count=int(row["negative_count"]),
                    neutral_count=int(row["neutral_count"]),
                    mean_sentiment_score=float(row["mean_sentiment_score"]),
                    headlines=list(row["headlines"]),
                    labels=list(row["labels"]),
                )

        return DailyNewsSentimentReport(
            ticker=symbol,
            target_date=target_date,
            headline_count=0,
            positive_count=0,
            negative_count=0,
            neutral_count=0,
            mean_sentiment_score=NEUTRAL_SENTIMENT_SCORE,
            headlines=[],
            labels=[],
        )