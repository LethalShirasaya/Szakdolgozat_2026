"""
Module: src.data.universe
Description: Defines the 30 US stocks used in the 2022-2025 BRC backtests and
             builds point-in-time price, volatility, and correlation tables
             for the Streamlit stock selector.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import yfinance as yf

from src.data.market_data import (
    CACHE_DIRECTORY_PATH,
    HistoricalAssetData,
    HistoricalMarketDataProvider,
    TRADING_DAYS_PER_YEAR,
)

logger = logging.getLogger(__name__)

# Universe lookback and fallback constants
TRAILING_RETURN_LOOKBACK_DAYS = 126  # ~6 months of trading days
PRE_2022_BUFFER_START_DATE = "2021-05-01"
PRE_2022_BUFFER_END_DATE = "2022-01-05"
PRE_2022_CACHE_FILENAME = "universe_2021_closes_cache.parquet"
PERCENT_MULTIPLIER = 100.0
ZERO_FLOAT = 0.0
DEFAULT_FALLBACK_VOL = 0.25
DEFAULT_FALLBACK_RF = 0.04


@dataclass(frozen=True)
class EquityMetadata:
    """
    Stores static display info (ticker, company name, sector) for one stock.

    Why: Lets the UI show readable names and sector groupings next to tickers.
    """

    ticker: str
    company_name: str
    sector: str

# 30 large-cap US stocks across major sectors (2022-2025)
US_TOP_30_UNIVERSE: Sequence[EquityMetadata] = (
    EquityMetadata("AAPL", "Apple Inc.", "Technology"),
    EquityMetadata("MSFT", "Microsoft Corp.", "Technology"),
    EquityMetadata("NVDA", "NVIDIA Corp.", "Technology"),
    EquityMetadata("AMZN", "Amazon.com Inc.", "Consumer Discretionary"),
    EquityMetadata("GOOGL", "Alphabet Inc.", "Communication Services"),
    EquityMetadata("META", "Meta Platforms Inc.", "Communication Services"),
    EquityMetadata("TSLA", "Tesla Inc.", "Consumer Discretionary"),
    EquityMetadata("BRK-B", "Berkshire Hathaway", "Financials"),
    EquityMetadata("LLY", "Eli Lilly & Co.", "Healthcare"),
    EquityMetadata("AVGO", "Broadcom Inc.", "Technology"),
    EquityMetadata("JPM", "JPMorgan Chase & Co.", "Financials"),
    EquityMetadata("V", "Visa Inc.", "Financials"),
    EquityMetadata("UNH", "UnitedHealth Group", "Healthcare"),
    EquityMetadata("XOM", "Exxon Mobil Corp.", "Energy"),
    EquityMetadata("MA", "Mastercard Inc.", "Financials"),
    EquityMetadata("JNJ", "Johnson & Johnson", "Healthcare"),
    EquityMetadata("PG", "Procter & Gamble", "Consumer Staples"),
    EquityMetadata("HD", "Home Depot Inc.", "Consumer Discretionary"),
    EquityMetadata("COST", "Costco Wholesale", "Consumer Staples"),
    EquityMetadata("ABBV", "AbbVie Inc.", "Healthcare"),
    EquityMetadata("MRK", "Merck & Co.", "Healthcare"),
    EquityMetadata("CRM", "Salesforce Inc.", "Technology"),
    EquityMetadata("CVX", "Chevron Corp.", "Energy"),
    EquityMetadata("AMD", "Advanced Micro Devices", "Technology"),
    EquityMetadata("NFLX", "Netflix Inc.", "Communication Services"),
    EquityMetadata("PEP", "PepsiCo Inc.", "Consumer Staples"),
    EquityMetadata("KO", "Coca-Cola Co.", "Consumer Staples"),
    EquityMetadata("WMT", "Walmart Inc.", "Consumer Staples"),
    EquityMetadata("BAC", "Bank of America", "Financials"),
    EquityMetadata("DIS", "Walt Disney Co.", "Communication Services"),
)

UNIVERSE_BY_TICKER: Dict[str, EquityMetadata] = {
    item.ticker: item for item in US_TOP_30_UNIVERSE
}


class UniverseCatalogService:
    """
    Loads stock histories and builds point-in-time summaries for the 30 stocks.

    Why: Ensures every table and chart only uses data up to simulation_date,
    preventing look-ahead bias during interactive BRC structuring.
    """

    def __init__(
        self,
        provider: HistoricalMarketDataProvider,
        cache_dir: Path = CACHE_DIRECTORY_PATH,
    ) -> None:
        self._provider = provider
        self._cache_dir = cache_dir
        self._asset_cache: Dict[str, HistoricalAssetData] = {}
        self._pre2022_closes: pd.DataFrame = self._load_or_fetch_pre2022_closes()

    def _load_or_fetch_pre2022_closes(self) -> pd.DataFrame:
        """
        Loads or downloads 2021 closing prices for the 30 universe stocks.

        Why: The main backtest files start in January 2022, so keeping 2021
        closes lets us compute accurate 6-month returns on early-2022 dates.
        """
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._cache_dir / PRE_2022_CACHE_FILENAME

        if cache_path.exists():
            try:
                df = pd.read_parquet(cache_path)
                df.index = pd.to_datetime(df.index).tz_localize(None)
                return df
            except Exception as exc:
                logger.warning("Could not read pre-2022 cache: %s", exc)

        tickers_list = [item.ticker for item in US_TOP_30_UNIVERSE]
        try:
            raw_data = yf.download(
                tickers=tickers_list,
                start=PRE_2022_BUFFER_START_DATE,
                end=PRE_2022_BUFFER_END_DATE,
                auto_adjust=True,
                progress=False,
            )
            if not raw_data.empty and "Close" in raw_data:
                close_df = raw_data["Close"].copy()
                close_df.index = pd.to_datetime(close_df.index).tz_localize(None)
                close_df.to_parquet(cache_path)
                return close_df
        except Exception as exc:
            logger.warning("Pre-2022 batch close download warning: %s", exc)

        return pd.DataFrame()

    def load_asset_dataset(self, ticker: str) -> HistoricalAssetData:
        """
        Loads a ticker's historical dataset and keeps it in memory for reuse.

        Why: Avoids reading the same Parquet file repeatedly when changing dates.
        """
        symbol = ticker.upper().strip()
        if symbol not in self._asset_cache:
            self._asset_cache[symbol] = self._provider.fetch_backtest_dataset(symbol)
        return self._asset_cache[symbol]

    def _prepend_pre2022_closes(
        self,
        symbol: str,
        close_series: pd.Series,
        min_required_length: int,
        fallback_cutoff: pd.Timestamp,
    ) -> pd.Series:
        """
        Prepends cached 2021 close prices when a 2022+ slice is shorter than needed.

        Why: Shared helper used for both 6-month returns and 1-year lookback charts.
        """
        if (
            len(close_series) > min_required_length
            or self._pre2022_closes.empty
            or symbol not in self._pre2022_closes.columns
        ):
            return close_series

        first_date = close_series.index[0] if not close_series.empty else fallback_cutoff
        pre_series = (
            self._pre2022_closes[symbol]
            .loc[self._pre2022_closes.index < first_date]
            .dropna()
        )
        if pre_series.empty:
            return close_series

        return pd.concat([pre_series, close_series])

    def _compute_trailing_6m_return_pct(
        self,
        symbol: str,
        prior_df: pd.DataFrame,
        current_spot: float,
    ) -> float:
        """
        Computes the 6-month (126 trading days) trailing return percentage.

        Why: Prepends 2021 buffer closes on early-2022 dates so returns stay accurate.
        """
        close_series = self._prepend_pre2022_closes(
            symbol=symbol,
            close_series=prior_df["Close"].copy(),
            min_required_length=TRAILING_RETURN_LOOKBACK_DAYS,
            fallback_cutoff=prior_df.index[-1],
        )

        if len(close_series) > TRAILING_RETURN_LOOKBACK_DAYS:
            past_spot = float(
                close_series.iloc[-1 - TRAILING_RETURN_LOOKBACK_DAYS]
            )
            return ((current_spot / past_spot) - 1.0) * PERCENT_MULTIPLIER

        if len(close_series) > 1:
            earliest_spot = float(close_series.iloc[0])
            return ((current_spot / earliest_spot) - 1.0) * PERCENT_MULTIPLIER

        if "log_return" in prior_df.columns:
            day_log_ret = float(prior_df.iloc[-1]["log_return"])
            return float(np.expm1(day_log_ret) * PERCENT_MULTIPLIER)

        return ZERO_FLOAT

    def build_universe_snapshot_table(
        self,
        simulation_date: str,
        tickers: Sequence[str] = tuple(UNIVERSE_BY_TICKER.keys()),
    ) -> pd.DataFrame:
        """
        Builds a summary table of spot, volatility, 6M return, and yield on simulation_date.

        Why: Provides the numbers shown on each stock tile in the 6x5 selector grid.
        """
        sim_ts = pd.Timestamp(simulation_date)
        rows: List[Dict[str, object]] = []

        for symbol in tickers:
            try:
                asset_data = self.load_asset_dataset(symbol)
                df = asset_data.prices
                prior_df = df.loc[df.index <= sim_ts]
                if prior_df.empty:
                    continue

                latest_row = prior_df.iloc[-1]
                spot = float(latest_row["Close"])
                vol = float(
                    latest_row.get(
                        "proxy_implied_volatility",
                        latest_row.get("rolling_volatility", DEFAULT_FALLBACK_VOL),
                    )
                )
                rf_rate = float(latest_row.get("risk_free_rate", DEFAULT_FALLBACK_RF))
                trailing_ret = self._compute_trailing_6m_return_pct(
                    symbol=symbol,
                    prior_df=prior_df,
                    current_spot=spot,
                )

                meta = UNIVERSE_BY_TICKER.get(
                    symbol, EquityMetadata(symbol, symbol, "Technology")
                )

                rows.append(
                    {
                        "ticker": symbol,
                        "company_name": meta.company_name,
                        "sector": meta.sector,
                        "spot_price": round(spot, 2),
                        "implied_vol_pct": round(vol * PERCENT_MULTIPLIER, 2),
                        "trailing_6m_return_pct": round(trailing_ret, 2),
                        "dividend_yield_pct": round(
                            asset_data.dividend_yield * PERCENT_MULTIPLIER, 2
                        ),
                        "risk_free_rate_pct": round(rf_rate * PERCENT_MULTIPLIER, 2),
                    }
                )
            except Exception as exc:
                logger.warning("Skipping universe snapshot for %s: %s", symbol, exc)

        return pd.DataFrame(rows)

    def extract_normalized_history(
        self,
        tickers: Sequence[str],
        simulation_date: str,
        lookback_days: int = TRADING_DAYS_PER_YEAR,
    ) -> pd.DataFrame:
        """
        Extracts past price histories normalized to 100% at simulation_date.

        Why: Lets the user compare past drawdowns against the chosen barrier level.
        """
        sim_ts = pd.Timestamp(simulation_date)
        series_dict: Dict[str, pd.Series] = {}

        for symbol in tickers:
            asset_data = self.load_asset_dataset(symbol)
            close_s = asset_data.prices.loc[
                asset_data.prices.index <= sim_ts, "Close"
            ].copy()
            close_s = self._prepend_pre2022_closes(
                symbol=symbol,
                close_series=close_s,
                min_required_length=lookback_days - 1,
                fallback_cutoff=sim_ts,
            )

            tail_s = close_s.tail(lookback_days)
            if not tail_s.empty:
                spot_at_sim = float(tail_s.iloc[-1])
                series_dict[symbol] = (tail_s / spot_at_sim) * PERCENT_MULTIPLIER

        return pd.DataFrame(series_dict).dropna(how="all")

    def compute_pair_correlation_matrix(
        self,
        tickers: Sequence[str],
        simulation_date: str,
        lookback_days: int = TRADING_DAYS_PER_YEAR,
    ) -> pd.DataFrame:
        """
        Calculates the historical return correlation matrix for 1-3 selected stocks.

        Why: Shows basket diversification and worst-of correlation risk before pricing.
        """
        sim_ts = pd.Timestamp(simulation_date)
        ret_dict: Dict[str, pd.Series] = {}

        for symbol in tickers:
            asset_data = self.load_asset_dataset(symbol)
            df = asset_data.prices.loc[asset_data.prices.index <= sim_ts].tail(
                lookback_days
            )
            ret_dict[symbol] = df["Close"].pct_change().dropna()

        aligned = pd.DataFrame(ret_dict).dropna()
        if aligned.empty:
            return pd.DataFrame(
                np.eye(len(tickers)), index=list(tickers), columns=list(tickers)
            )
        return aligned.corr()