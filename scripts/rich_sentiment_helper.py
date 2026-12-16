"""
Module: scripts.rich_sentiment_helper
Description: Extracts extra causal news features (event-weighted sentiment,
             rolling news volume shock, and headline disagreement) from
             pre-scored FinGPT Parquet caches and runs the rich-signal
             balanced hedging strategy.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.market_data import CACHE_DIRECTORY_PATH
from src.hedging.portfolio_hedger import (
    CALLED_REGIME_LABEL,
    DailyHedgingStepRecord,
    HedgingBacktestSummary,
    MIN_REMAINING_TENOR_YEARS,
    MIN_SPOT_EPSILON,
    PERCENT_MULTIPLIER,
    SellSidePortfolioHedger,
    ZERO_FLOAT,
)
from src.hedging.sentiment_engine import (
    MAX_SENTIMENT_BOUND,
    MIN_SENTIMENT_BOUND,
    NEUTRAL_SENTIMENT_SCORE,
    REGIME_KNOCKED_IN,
    SentimentHedgeAdjustment,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIT_BOUND = 1.0

# Rich news feature extraction and no-trade band tightening constants
VOLUME_ROLLING_WINDOW_DAYS = 20
VOLUME_MIN_PERIODS = 5
VOLUME_RATIO_BASELINE = 1.25
VOLUME_RATIO_FULL_SHOCK = 1.75
EVENT_KEYWORD_WEIGHT = 2.50
DISAGREEMENT_TILT_DAMPING = 0.70
RICH_VOLUME_BAND_TIGHTEN = 0.45
RICH_DISAGREEMENT_BAND_TIGHTEN = 0.35
RICH_BAND_FLOOR = 0.45

# Keywords identifying high-impact corporate events in headlines
HIGH_IMPACT_KEYWORDS: Tuple[str, ...] = (
    "earnings",
    "guidance",
    "revenue",
    "eps",
    "profit",
    "outlook",
    "downgrade",
    "upgrade",
    "price target",
    "sec",
    "lawsuit",
    "antitrust",
    "investigation",
    "probe",
    "fine",
    "recall",
    "fda",
    "approval",
    "merger",
    "acquisition",
    "layoff",
    "cut",
    "miss",
    "beat",
    "bankruptcy",
    "default",
    "tariff",
    "warning",
    "plunge",
    "surge",
)

LABEL_SCORE_MAP: Dict[str, float] = {
    "positive": 1.0,
    "neutral": 0.0,
    "negative": -1.0,
}


@dataclass
class RichDailySignals:
    """
    Stores daily event-weighted sentiment, volume shock, and disagreement matrices.

    Why: Passes the extra news features into the hedger cleanly alongside standard
    backtest inputs without altering the core src/ data structures.
    """

    event_sent_matrix: List[List[float]]
    volume_shock_matrix: List[List[float]]
    disagreement_matrix: List[List[float]]


class RichSentimentCacheLoader:
    """
    Reads pre-scored FinGPT Parquet caches and computes causal rich news features.

    Why: Extracts event weighting, news volume surges, and headline dispersion
    from already scored caches without running any extra LLM inference.
    """

    def __init__(self) -> None:
        self._cache_index: Dict[str, Path] = self._discover_parquet_files()
        self._ticker_tables: Dict[str, pd.DataFrame] = {}

    @staticmethod
    def _discover_parquet_files() -> Dict[str, Path]:
        """Finds per-ticker FinGPT sentiment Parquet cache files on disk."""
        search_dirs = (
            CACHE_DIRECTORY_PATH,
            CACHE_DIRECTORY_PATH / "sentiment",
            CACHE_DIRECTORY_PATH / "fingpt",
            PROJECT_ROOT / "data" / "cache",
            PROJECT_ROOT / "data" / "sentiment",
            PROJECT_ROOT / "data" / "processed",
        )
        found: Dict[str, Path] = {}
        for folder in search_dirs:
            if not folder.exists():
                continue
            for path in folder.rglob("*.parquet"):
                fname = path.name.lower()
                if "sentiment" not in fname and "fingpt" not in fname:
                    continue
                ticker_prefix = path.name.split("_")[0].upper()
                if ticker_prefix and ticker_prefix not in found:
                    found[ticker_prefix] = path
        return found

    @staticmethod
    def _compute_event_weighted_score(
        headlines_val: Any,
        labels_val: Any,
        fallback_mean: float,
    ) -> float:
        """Gives higher weight to headlines mentioning key corporate catalysts."""
        if headlines_val is None or labels_val is None:
            return fallback_mean

        try:
            headlines_seq = list(headlines_val)
            labels_seq = list(labels_val)
        except TypeError:
            return fallback_mean

        if not headlines_seq or len(headlines_seq) != len(labels_seq):
            return fallback_mean

        weighted_sum = ZERO_FLOAT
        weight_total = ZERO_FLOAT
        for text, lbl in zip(headlines_seq, labels_seq):
            score = LABEL_SCORE_MAP.get(str(lbl).strip().lower(), ZERO_FLOAT)
            text_lower = str(text).lower()
            is_catalyst = any(kw in text_lower for kw in HIGH_IMPACT_KEYWORDS)
            weight = EVENT_KEYWORD_WEIGHT if is_catalyst else UNIT_BOUND
            weighted_sum += weight * score
            weight_total += weight

        if weight_total <= ZERO_FLOAT:
            return fallback_mean

        clamped = max(
            MIN_SENTIMENT_BOUND,
            min(MAX_SENTIMENT_BOUND, weighted_sum / weight_total),
        )
        return float(clamped)

    @staticmethod
    def _compute_disagreement(
        headline_count: float,
        pos_count: float,
        neg_count: float,
    ) -> float:
        """Computes label variance in [0, 1] to measure mixed daily headlines."""
        if headline_count <= UNIT_BOUND:
            return ZERO_FLOAT

        p_pos = max(ZERO_FLOAT, pos_count / headline_count)
        p_neg = max(ZERO_FLOAT, neg_count / headline_count)
        mean_val = p_pos - p_neg
        variance = (p_pos + p_neg) - (mean_val ** 2)
        return float(max(ZERO_FLOAT, min(UNIT_BOUND, variance)))

    def _load_ticker_features(self, ticker: str) -> pd.DataFrame:
        """Loads one stock's sentiment cache and derives causal daily features."""
        symbol = ticker.upper().strip()
        if symbol in self._ticker_tables:
            return self._ticker_tables[symbol]

        path = self._cache_index.get(symbol)
        if path is None or not path.exists():
            self._ticker_tables[symbol] = pd.DataFrame()
            return self._ticker_tables[symbol]

        try:
            df = pd.read_parquet(path).copy()
        except Exception as exc:
            logger.warning(
                "Could not read rich sentiment cache for %s: %s", symbol, exc
            )
            self._ticker_tables[symbol] = pd.DataFrame()
            return self._ticker_tables[symbol]

        raw_dates = df["date"] if "date" in df.columns else df.index
        parsed_dates = pd.DatetimeIndex(
            pd.to_datetime(raw_dates, errors="coerce")
        )
        if parsed_dates.tz is not None:
            parsed_dates = parsed_dates.tz_localize(None)

        df["_date_str"] = parsed_dates.strftime("%Y-%m-%d")
        df = df.dropna(subset=["_date_str"]).sort_values("_date_str")
        df = df.drop_duplicates(subset=["_date_str"], keep="last")

        hl_col = "headlines" if "headlines" in df.columns else None
        lb_col = "labels" if "labels" in df.columns else None

        counts = pd.to_numeric(
            df.get("headline_count", 0), errors="coerce"
        ).fillna(ZERO_FLOAT)
        pos_c = pd.to_numeric(
            df.get("positive_count", 0), errors="coerce"
        ).fillna(ZERO_FLOAT)
        neg_c = pd.to_numeric(
            df.get("negative_count", 0), errors="coerce"
        ).fillna(ZERO_FLOAT)
        means = pd.to_numeric(
            df.get("mean_sentiment_score", 0.0), errors="coerce"
        ).fillna(ZERO_FLOAT)

        # Causal 20-day baseline (shifted by 1 day so today's count is excluded)
        trailing_vol = (
            counts.shift(1)
            .rolling(VOLUME_ROLLING_WINDOW_DAYS, min_periods=VOLUME_MIN_PERIODS)
            .mean()
            .fillna(counts.expanding().mean().shift(1))
            .fillna(UNIT_BOUND)
        )
        vol_ratio = counts / np.maximum(UNIT_BOUND, trailing_vol)
        vol_shock = np.clip(
            (vol_ratio - VOLUME_RATIO_BASELINE) / VOLUME_RATIO_FULL_SHOCK,
            ZERO_FLOAT,
            UNIT_BOUND,
        )

        event_scores: List[float] = []
        disagreements: List[float] = []
        for row_idx in range(len(df)):
            fb_mean = float(means.iloc[row_idx])
            hl_val = df[hl_col].iloc[row_idx] if hl_col else None
            lb_val = df[lb_col].iloc[row_idx] if lb_col else None
            event_scores.append(
                self._compute_event_weighted_score(hl_val, lb_val, fb_mean)
            )
            disagreements.append(
                self._compute_disagreement(
                    float(counts.iloc[row_idx]),
                    float(pos_c.iloc[row_idx]),
                    float(neg_c.iloc[row_idx]),
                )
            )

        out_df = pd.DataFrame(
            {
                "event_score": event_scores,
                "volume_shock": vol_shock.to_numpy(dtype=float),
                "disagreement": disagreements,
            },
            index=df["_date_str"].to_numpy(),
        )
        self._ticker_tables[symbol] = out_df
        return out_df

    def build_basket_rich_signals(
        self,
        dates_str: Sequence[str],
        tickers: Sequence[str],
        fallback_sent_matrix: Sequence[Sequence[float]],
    ) -> RichDailySignals:
        """Aligns rich FinGPT daily features to a contract's trading dates."""
        num_days = len(dates_str)
        num_assets = len(tickers)

        event_mat = [
            [float(fallback_sent_matrix[t][a]) for a in range(num_assets)]
            for t in range(num_days)
        ]
        vol_mat = [[ZERO_FLOAT] * num_assets for _ in range(num_days)]
        dis_mat = [[ZERO_FLOAT] * num_assets for _ in range(num_days)]

        for a_idx, ticker in enumerate(tickers):
            feat_df = self._load_ticker_features(ticker)
            if feat_df.empty:
                continue
            for t_idx, dt_str in enumerate(dates_str):
                if dt_str in feat_df.index:
                    row = feat_df.loc[dt_str]
                    event_mat[t_idx][a_idx] = float(row["event_score"])
                    vol_mat[t_idx][a_idx] = float(row["volume_shock"])
                    dis_mat[t_idx][a_idx] = float(row["disagreement"])

        return RichDailySignals(
            event_sent_matrix=event_mat,
            volume_shock_matrix=vol_mat,
            disagreement_matrix=dis_mat,
        )


class RichSignalPortfolioHedger(SellSidePortfolioHedger):
    """
    Extends SellSidePortfolioHedger with volume-shock and disagreement scaling.

    Why: Reuses the exact cash carry, CRN Greek cache, early-call unwind, and
    no-trade band mechanics from the base hedger while tightening bands and
    dampening directional tilts on noisy or high-volume news days.
    """

    @staticmethod
    def _compute_rich_band_tightening_factor(
        vol_shock: float,
        disagreement: float,
    ) -> float:
        """
        Computes a tightening factor in [RICH_BAND_FLOOR, 1.0] for busy news days.

        Why: Shrinks the no-trade band during news spikes or conflicting headlines
        while keeping the directional buy/sell asymmetry intact.
        """
        raw_factor = (
            UNIT_BOUND
            - (RICH_VOLUME_BAND_TIGHTEN * vol_shock)
            - (RICH_DISAGREEMENT_BAND_TIGHTEN * disagreement)
        )
        return float(max(RICH_BAND_FLOOR, raw_factor))

    def _compute_rich_target_shares(
        self,
        step_idx: int,
        adjustments: Sequence[SentimentHedgeAdjustment],
        current_shares: Sequence[float],
        conv_ratios: Sequence[float],
        vol_shocks: Sequence[float],
        disagreements: Sequence[float],
    ) -> List[float]:
        """Computes post-band target shares using rich volume and dispersion signals."""
        target_shares_list: List[float] = []

        for a_idx, adj in enumerate(adjustments):
            vol_shock = vol_shocks[a_idx]
            disagreement = disagreements[a_idx]

            if adj.active_regime == REGIME_KNOCKED_IN:
                desired_sh = adj.adjusted_shares
            else:
                damp = UNIT_BOUND - (DISAGREEMENT_TILT_DAMPING * disagreement)
                share_diff = adj.adjusted_shares - adj.theoretical_shares
                desired_sh = adj.theoretical_shares + (damp * share_diff)

            base_buy_mult, base_sell_mult = (
                self._sentiment_engine.compute_asymmetric_band_multipliers(
                    smoothed_sentiment=adj.smoothed_sentiment_score,
                    barrier_proximity=adj.barrier_proximity,
                    raw_sentiment=adj.raw_sentiment_score,
                    effective_signal=adj.effective_sentiment_signal,
                    active_regime=adj.active_regime,
                )
            )
            rich_factor = self._compute_rich_band_tightening_factor(
                vol_shock=vol_shock,
                disagreement=disagreement,
            )

            target_sh = self._apply_no_trade_band(
                step_idx=step_idx,
                desired_shares=desired_sh,
                current_shares=current_shares[a_idx],
                conversion_ratio=conv_ratios[a_idx],
                use_sentiment_overlay=True,
                band_multiplier=base_buy_mult * rich_factor,
                sell_band_multiplier=base_sell_mult * rich_factor,
            )
            target_shares_list.append(target_sh)

        return target_shares_list

    def run_rich_basket_backtest(
        self,
        strategy_name: str,
        dates: Sequence[str],
        spot_matrix: Sequence[Sequence[float]],
        risk_free_rates: Sequence[float],
        volatility_matrix: Sequence[Sequence[float]],
        remaining_tenors: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        dividend_yields: Sequence[float],
        correlation_matrix: np.ndarray,
        coupon_rate: float,
        nominal_value: float,
        rich_signals: RichDailySignals,
        early_call_date: Optional[str] = None,
    ) -> HedgingBacktestSummary:
        """Runs the rich-signal balanced FinGPT hedging simulation for a BRC."""
        self._validate_basket_inputs(
            dates=dates,
            spot_matrix=spot_matrix,
            risk_free_rates=risk_free_rates,
            volatility_matrix=volatility_matrix,
            remaining_tenors=remaining_tenors,
            initial_spots=initial_spots,
            barrier_levels=barrier_levels,
            dividend_yields=dividend_yields,
            nominal_value=nominal_value,
        )

        num_steps = len(dates)
        num_assets = len(initial_spots)
        records: List[DailyHedgingStepRecord] = []
        current_shares = [ZERO_FLOAT] * num_assets
        smoothed_sentiments: Optional[List[float]] = None
        baseline_sentiments: Optional[List[float]] = None
        cash_balance = ZERO_FLOAT
        cumulative_tc = ZERO_FLOAT
        cumulative_turnover = ZERO_FLOAT
        barrier_breached = False
        dt_floor = MIN_REMAINING_TENOR_YEARS
        conv_ratios = [
            nominal_value / max(MIN_SPOT_EPSILON, float(s0))
            for s0 in initial_spots
        ]

        for idx in range(num_steps):
            spots = [float(s) for s in spot_matrix[idx]]
            vols = [float(v) for v in volatility_matrix[idx]]
            rf_rate = float(risk_free_rates[idx])
            tau = max(dt_floor, float(remaining_tenors[idx]))
            raw_sents = [float(x) for x in rich_signals.event_sent_matrix[idx]]
            is_called = (
                early_call_date is not None and dates[idx] >= early_call_date
            )

            if not is_called and any(
                s <= b for s, b in zip(spots, barrier_levels)
            ):
                barrier_breached = True

            was_prev_called = (
                idx > 0
                and early_call_date is not None
                and dates[idx - 1] >= early_call_date
            )
            if idx > 0 and not was_prev_called:
                dt_step = max(
                    dt_floor,
                    float(remaining_tenors[idx - 1])
                    - float(remaining_tenors[idx]),
                )
                cash_balance = self._accrue_overnight_carry(
                    cash_balance=cash_balance,
                    current_shares=current_shares,
                    prev_spots=spot_matrix[idx - 1],
                    dividend_yields=dividend_yields,
                    rf_rate=rf_rate,
                    dt_step=dt_step,
                )

            if is_called:
                if idx > 0 and not was_prev_called:
                    unwind_greeks = self._calculator.calculate_basket_greeks(
                        spot_prices=spots,
                        barrier_levels=barrier_levels,
                        risk_free_rate=rf_rate,
                        dividend_yields=dividend_yields,
                        volatilities=vols,
                        correlation_matrix=correlation_matrix,
                        remaining_tenor_years=tau,
                        initial_spots=initial_spots,
                        coupon_rate=coupon_rate,
                        barrier_already_breached=barrier_breached,
                        is_american=True,
                    )
                    cash_balance += unwind_greeks.dip_value_pct * nominal_value

                dip_asset_usd = ZERO_FLOAT
                brc_fair_value_usd = nominal_value
                target_shares_list = [ZERO_FLOAT] * num_assets
                active_regimes = [CALLED_REGIME_LABEL] * num_assets
                if smoothed_sentiments is None:
                    smoothed_sentiments = [NEUTRAL_SENTIMENT_SCORE] * num_assets
                if baseline_sentiments is None:
                    baseline_sentiments = [NEUTRAL_SENTIMENT_SCORE] * num_assets
            else:
                greeks = self._calculator.calculate_basket_greeks(
                    spot_prices=spots,
                    barrier_levels=barrier_levels,
                    risk_free_rate=rf_rate,
                    dividend_yields=dividend_yields,
                    volatilities=vols,
                    correlation_matrix=correlation_matrix,
                    remaining_tenor_years=tau,
                    initial_spots=initial_spots,
                    coupon_rate=coupon_rate,
                    barrier_already_breached=barrier_breached,
                    is_american=True,
                )
                dip_asset_usd = greeks.dip_value_pct * nominal_value
                brc_fair_value_usd = greeks.brc_value_pct * nominal_value

                if idx == 0:
                    cash_balance = -dip_asset_usd

                adjustments = self._sentiment_engine.adjust_basket_hedges(
                    theoretical_cash_deltas=greeks.deltas,
                    spot_prices=spots,
                    initial_spots=initial_spots,
                    barrier_levels=barrier_levels,
                    nominal_value=nominal_value,
                    raw_sentiment_scores=raw_sents,
                    previous_smoothed_sentiments=smoothed_sentiments,
                    previous_baseline_sentiments=baseline_sentiments,
                    barrier_already_breached=barrier_breached,
                )
                smoothed_sentiments = [
                    adj.smoothed_sentiment_score for adj in adjustments
                ]
                baseline_sentiments = [
                    adj.baseline_sentiment_score for adj in adjustments
                ]
                active_regimes = [adj.active_regime for adj in adjustments]

                target_shares_list = self._compute_rich_target_shares(
                    step_idx=idx,
                    adjustments=adjustments,
                    current_shares=current_shares,
                    conv_ratios=conv_ratios,
                    vol_shocks=rich_signals.volume_shock_matrix[idx],
                    disagreements=rich_signals.disagreement_matrix[idx],
                )

            cash_balance, step_tc_usd, step_traded_shares = (
                self._execute_rebalance_trades(
                    current_shares=current_shares,
                    target_shares=target_shares_list,
                    spots=spots,
                    cash_balance=cash_balance,
                )
            )
            cumulative_tc += step_tc_usd
            cumulative_turnover += step_traded_shares

            equity_val = sum(
                sh * sp for sh, sp in zip(current_shares, spots)
            )
            hedge_port = cash_balance + equity_val
            net_pnl_usd = hedge_port + dip_asset_usd
            moneynesses = [sp / s0 for sp, s0 in zip(spots, initial_spots)]
            worst_idx = int(np.argmin(moneynesses))

            records.append(
                DailyHedgingStepRecord(
                    date=dates[idx],
                    spot_price=spots[worst_idx],
                    moneyness_pct=moneynesses[worst_idx] * PERCENT_MULTIPLIER,
                    brc_fair_value_usd=brc_fair_value_usd,
                    dip_asset_usd=dip_asset_usd,
                    raw_sentiment=raw_sents[worst_idx],
                    smoothed_sentiment=smoothed_sentiments[worst_idx],
                    active_regime=active_regimes[worst_idx],
                    target_shares=sum(current_shares),
                    traded_shares=step_traded_shares,
                    transaction_cost_usd=step_tc_usd,
                    hedge_portfolio_usd=hedge_port,
                    net_hedging_pnl_usd=net_pnl_usd,
                )
            )

        pnl_arr = np.array([r.net_hedging_pnl_usd for r in records], dtype=float)
        pnl_vol, max_dd = self._compute_risk_metrics(pnl_arr)

        return HedgingBacktestSummary(
            strategy_name=strategy_name,
            terminal_hedging_pnl_usd=float(pnl_arr[-1]),
            pnl_volatility_usd=pnl_vol,
            max_drawdown_usd=max_dd,
            total_transaction_costs_usd=cumulative_tc,
            total_shares_traded=cumulative_turnover,
            barrier_breached=barrier_breached,
            daily_records=records,
        )