"""
Module: src.hedging.sentiment_engine
Description: Converts daily FinGPT news sentiment into regime-aware BRC hedge
             adjustments and asymmetric no-trade band multipliers for sell-side
             dynamic hedging.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, TYPE_CHECKING, Tuple

if TYPE_CHECKING:
    from src.services.sentiment_service import LocalFinGPTAnalyzer

# Mapping from FinGPT text labels to numeric sentiment scores
SENTIMENT_LABEL_SCORES: Dict[str, float] = {
    "positive": 1.0,
    "neutral": 0.0,
    "negative": -1.0,
}

# Barrier hedge regime labels
REGIME_SUB_CONVERSION = "SUB_CONVERSION_ZONE"
REGIME_SUPER_DELTA_CLIFF = "SUPER_DELTA_CLIFF_ZONE"
REGIME_KNOCKED_IN = "KNOCKED_IN_REGIME"

# Default engine hyperparameters
DEFAULT_PRE_HEDGE_ALPHA = 0.35
DEFAULT_CLIFF_DAMPENING_BETA = 0.70
DEFAULT_EMA_SMOOTHING_FACTOR = 0.40

# Baseline tracking and composite sentiment signal weights
DEFAULT_BASELINE_EMA_FACTOR = 0.05
ANOMALY_SIGNAL_GAIN = 2.00
LEVEL_SIGNAL_WEIGHT = 0.45
ANOMALY_SIGNAL_WEIGHT = 0.55

# Regime-specific hedge adjustment limits
MIN_ACTIVE_PROXIMITY_FLOOR = 0.45
SUB_CONVERSION_TILT_SCALE = 0.12
MIN_SUB_CONVERSION_MULTIPLIER = 0.96
MAX_SUB_CONVERSION_MULTIPLIER = 1.04
CLIFF_BEARISH_ACTIVATION_THRESHOLD = -0.45
RECOVERY_GUARD_TOLERANCE = 0.05
RECOVERING_BEAR_DAMPING_FACTOR = 0.30
DEFAULT_CLIFF_BULL_REBOUND_BOOST = 0.03
MAX_SUPER_DELTA_MULTIPLIER = 1.04
MIN_CLIFF_EXCESS_RETENTION = 0.85

# Adaptive and asymmetric no-trade band scaling constants
CALM_BAND_WIDENING_SCALE = 1.15
CALM_PROXIMITY_DECAY_WEIGHT = 0.35
STRESS_BAND_TIGHTENING_SCALE = 0.55
MIN_SUB_BAND_MULTIPLIER = 0.65
MIN_CLIFF_BAND_MULTIPLIER = 0.05
MAX_CLIFF_BAND_MULTIPLIER = 0.35
CLIFF_BULL_RELIEF_THRESHOLD = 0.15
MAX_ADAPTIVE_BAND_MULTIPLIER = 1.65

ASYMMETRIC_BAND_SENSITIVITY = 0.45
MIN_ASYMMETRIC_EDGE_FACTOR = 0.55
MAX_ASYMMETRIC_EDGE_FACTOR = 1.45

# General numerical bounds
MIN_SENTIMENT_BOUND = -1.0
MAX_SENTIMENT_BOUND = 1.0
NEUTRAL_SENTIMENT_SCORE = 0.0
UNIT_BOUND = 1.0
ZERO_FLOAT = 0.0


@dataclass(frozen=True)
class SentimentHedgeAdjustment:
    """
    Stores both baseline Black-Scholes and FinGPT-adjusted hedge values for one day.

    Why: Makes backtest logs easy to audit by keeping theoretical and sentiment-
    adjusted share targets side by side.
    """

    raw_sentiment_score: float
    smoothed_sentiment_score: float
    barrier_proximity: float
    conversion_ratio_shares: float
    theoretical_cash_delta: float
    adjusted_cash_delta: float
    theoretical_shares: float
    adjusted_shares: float
    active_regime: str
    baseline_sentiment_score: float = ZERO_FLOAT
    effective_sentiment_signal: float = ZERO_FLOAT


class SentimentHedgingEngine:
    """
    Adjusts sell-side BRC share hedges and rebalancing bands using FinGPT news sentiment.

    Why: Standard delta hedging incurs high turnover and whipsaw losses near the
    knock-in barrier; this layer adapts hedge sizing and no-trade bands based on
    barrier proximity and news sentiment surprises.
    """

    def __init__(
        self,
        analyzer: Optional["LocalFinGPTAnalyzer"] = None,
        pre_hedge_alpha: float = DEFAULT_PRE_HEDGE_ALPHA,
        cliff_dampening_beta: float = DEFAULT_CLIFF_DAMPENING_BETA,
        ema_smoothing_factor: float = DEFAULT_EMA_SMOOTHING_FACTOR,
    ) -> None:
        if not (ZERO_FLOAT <= pre_hedge_alpha <= UNIT_BOUND):
            raise ValueError("pre_hedge_alpha must lie within [0.0, 1.0].")
        if not (ZERO_FLOAT <= cliff_dampening_beta <= UNIT_BOUND):
            raise ValueError("cliff_dampening_beta must lie within [0.0, 1.0].")
        if not (ZERO_FLOAT < ema_smoothing_factor <= UNIT_BOUND):
            raise ValueError("ema_smoothing_factor must lie within (0.0, 1.0].")

        self._analyzer = analyzer
        self._pre_hedge_alpha = pre_hedge_alpha
        self._cliff_dampening_beta = cliff_dampening_beta
        self._ema_alpha = ema_smoothing_factor

    def score_daily_headlines(self, headlines: Sequence[str]) -> float:
        """
        Scores a list of daily headlines with FinGPT and returns their average.

        Why: Combines multiple same-day headlines into one score in [-1.0, +1.0].
        """
        if not headlines:
            return NEUTRAL_SENTIMENT_SCORE

        if self._analyzer is None:
            raise RuntimeError(
                "LocalFinGPTAnalyzer instance is required to score raw headlines."
            )

        scores: List[float] = []
        for headline in headlines:
            if not headline or not headline.strip():
                continue
            label = self._analyzer.analyze_sentiment(headline)
            scores.append(
                SENTIMENT_LABEL_SCORES.get(label, NEUTRAL_SENTIMENT_SCORE)
            )

        if not scores:
            return NEUTRAL_SENTIMENT_SCORE

        return float(sum(scores) / len(scores))

    def update_smoothed_sentiment(
        self,
        daily_raw_score: float,
        previous_smoothed_score: Optional[float] = None,
    ) -> float:
        """
        Smooths daily sentiment scores using an exponential moving average (EMA).

        Why: Reduces day-to-day noise so one outlier headline does not trigger
        unnecessary rebalancing trades.
        """
        clamped_raw = max(
            MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, float(daily_raw_score))
        )
        if previous_smoothed_score is None:
            return clamped_raw

        smoothed = (
            self._ema_alpha * clamped_raw
            + (UNIT_BOUND - self._ema_alpha) * previous_smoothed_score
        )
        return float(max(MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, smoothed)))

    @staticmethod
    def _compute_barrier_proximity(
        spot_price: float,
        initial_spot: float,
        barrier_level: float,
    ) -> float:
        """
        Computes normalized proximity to the knock-in barrier in [0.0, 1.0].

        Why: Keeps sentiment adjustments small near the initial price (0.0) and
        gradually increases their weight as the stock approaches the barrier (1.0).
        """
        initial_buffer = initial_spot - barrier_level
        if initial_buffer <= ZERO_FLOAT:
            return UNIT_BOUND

        current_distance = spot_price - barrier_level
        raw_proximity = UNIT_BOUND - (current_distance / initial_buffer)
        return float(max(ZERO_FLOAT, min(UNIT_BOUND, raw_proximity)))

    @staticmethod
    def _is_bearish_news_recovering(
        raw_sentiment: float,
        smoothed_sentiment: float,
    ) -> bool:
        """
        Checks whether fresh daily news is rebounding above a still-negative EMA.

        Why: Prevents lagged defensive cuts right as news and prices begin to recover.
        """
        return (
            smoothed_sentiment < ZERO_FLOAT
            and raw_sentiment > (smoothed_sentiment + RECOVERY_GUARD_TOLERANCE)
        )

    @staticmethod
    def update_baseline_sentiment(
        daily_raw_score: float,
        previous_baseline_score: Optional[float] = None,
    ) -> float:
        """
        Updates a slow causal EMA baseline for each stock's typical news tone.

        Why: Financial news tends to be slightly positive on average; tracking a
        slow baseline helps spot sudden negative drops relative to normal coverage.
        """
        clamped_raw = max(
            MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, float(daily_raw_score))
        )
        if previous_baseline_score is None:
            return clamped_raw

        baseline = (
            DEFAULT_BASELINE_EMA_FACTOR * clamped_raw
            + (UNIT_BOUND - DEFAULT_BASELINE_EMA_FACTOR) * previous_baseline_score
        )
        return float(
            max(MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, baseline))
        )

    @staticmethod
    def compute_effective_sentiment_signal(
        smoothed_sentiment: float,
        baseline_sentiment: float,
    ) -> float:
        """
        Combines the current sentiment level with its surprise vs. the slow baseline.

        Why: Reacts quickly to sudden negative shocks while staying negative
        during prolonged market downturns when the baseline drifts lower too.
        """
        raw_anomaly = smoothed_sentiment - baseline_sentiment
        scaled_anomaly = max(
            MIN_SENTIMENT_BOUND,
            min(MAX_SENTIMENT_BOUND, ANOMALY_SIGNAL_GAIN * raw_anomaly),
        )
        composite = (
            LEVEL_SIGNAL_WEIGHT * smoothed_sentiment
            + ANOMALY_SIGNAL_WEIGHT * scaled_anomaly
        )
        return float(
            max(MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, composite))
        )

    def _calculate_sub_conversion_shares(
        self,
        theo_shares: float,
        active_cap: float,
        raw_sentiment: float,
        smoothed_sentiment: float,
        effective_signal: float,
        eff_proximity: float,
    ) -> float:
        """
        Applies a small, bounded sentiment tilt when theoretical Delta <= 1.0x cap.

        Why: Slightly adjusts share exposure with news direction while capping the
        multiplier to [0.96, 1.04] so tracking risk stays tightly controlled.
        """
        active_sig = effective_signal
        if active_sig < ZERO_FLOAT and self._is_bearish_news_recovering(
            raw_sentiment, smoothed_sentiment
        ):
            active_sig = active_sig * RECOVERING_BEAR_DAMPING_FACTOR

        raw_tilt = (
            SUB_CONVERSION_TILT_SCALE
            * self._pre_hedge_alpha
            * active_sig
            * eff_proximity
        )
        multiplier = max(
            MIN_SUB_CONVERSION_MULTIPLIER,
            min(MAX_SUB_CONVERSION_MULTIPLIER, UNIT_BOUND + raw_tilt),
        )
        return max(ZERO_FLOAT, min(active_cap, theo_shares * multiplier))

    def compute_adaptive_band_multiplier(
        self,
        smoothed_sentiment: float,
        barrier_proximity: float,
        raw_sentiment: Optional[float] = None,
        effective_signal: Optional[float] = None,
        active_regime: str = REGIME_SUB_CONVERSION,
    ) -> float:
        """
        Scales the no-trade band width based on barrier regime and news sentiment.

        Why: Widens the band on calm days to save transaction costs, and tightens
        it sharply near the Super-Delta barrier cliff so hedging does not lag.
        """
        sig = (
            float(effective_signal)
            if effective_signal is not None
            else float(smoothed_sentiment)
        )
        clamped_sig = max(MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, sig))
        clamped_prox = max(ZERO_FLOAT, min(UNIT_BOUND, float(barrier_proximity)))

        if active_regime == REGIME_SUPER_DELTA_CLIFF:
            if clamped_sig <= CLIFF_BULL_RELIEF_THRESHOLD:
                return MIN_CLIFF_BAND_MULTIPLIER
            relief_ratio = (clamped_sig - CLIFF_BULL_RELIEF_THRESHOLD) / (
                UNIT_BOUND - CLIFF_BULL_RELIEF_THRESHOLD
            )
            cliff_mult = MIN_CLIFF_BAND_MULTIPLIER + (
                (MAX_CLIFF_BAND_MULTIPLIER - MIN_CLIFF_BAND_MULTIPLIER)
                * relief_ratio
            )
            return float(
                max(
                    MIN_CLIFF_BAND_MULTIPLIER,
                    min(MAX_CLIFF_BAND_MULTIPLIER, cliff_mult),
                )
            )

        if clamped_sig >= ZERO_FLOAT:
            distance_relief = UNIT_BOUND - (
                CALM_PROXIMITY_DECAY_WEIGHT * clamped_prox
            )
            calm_delta = (
                CALM_BAND_WIDENING_SCALE
                * self._pre_hedge_alpha
                * clamped_sig
                * distance_relief
            )
            return float(
                max(
                    UNIT_BOUND,
                    min(MAX_ADAPTIVE_BAND_MULTIPLIER, UNIT_BOUND + calm_delta),
                )
            )

        if raw_sentiment is not None and self._is_bearish_news_recovering(
            float(raw_sentiment), float(smoothed_sentiment)
        ):
            return UNIT_BOUND

        stress_weight = max(MIN_ACTIVE_PROXIMITY_FLOOR, clamped_prox)
        stress_delta = (
            STRESS_BAND_TIGHTENING_SCALE
            * self._pre_hedge_alpha
            * clamped_sig
            * stress_weight
        )
        return float(
            max(MIN_SUB_BAND_MULTIPLIER, min(UNIT_BOUND, UNIT_BOUND + stress_delta))
        )

    def compute_asymmetric_band_multipliers(
        self,
        smoothed_sentiment: float,
        barrier_proximity: float,
        raw_sentiment: Optional[float] = None,
        effective_signal: Optional[float] = None,
        active_regime: str = REGIME_SUB_CONVERSION,
    ) -> Tuple[float, float]:
        """
        Returns separate (buy_multiplier, sell_multiplier) no-trade band factors.

        Why: On negative news, makes the hedge more reluctant to buy extra shares
        while allowing faster trimming; on positive news, does the opposite.
        """
        base_mult = self.compute_adaptive_band_multiplier(
            smoothed_sentiment=smoothed_sentiment,
            barrier_proximity=barrier_proximity,
            raw_sentiment=raw_sentiment,
            effective_signal=effective_signal,
            active_regime=active_regime,
        )
        sig = (
            float(effective_signal)
            if effective_signal is not None
            else float(smoothed_sentiment)
        )
        clamped_sig = max(MIN_SENTIMENT_BOUND, min(MAX_SENTIMENT_BOUND, sig))
        if clamped_sig < ZERO_FLOAT and raw_sentiment is not None:
            if self._is_bearish_news_recovering(
                float(raw_sentiment), float(smoothed_sentiment)
            ):
                clamped_sig *= RECOVERING_BEAR_DAMPING_FACTOR

        # Bearish (sig < 0): wider buy edge, tighter sell edge; bullish: reversed
        edge_shift = (
            ASYMMETRIC_BAND_SENSITIVITY * self._pre_hedge_alpha * clamped_sig
        )
        buy_edge = max(
            MIN_ASYMMETRIC_EDGE_FACTOR,
            min(MAX_ASYMMETRIC_EDGE_FACTOR, UNIT_BOUND - edge_shift),
        )
        sell_edge = max(
            MIN_ASYMMETRIC_EDGE_FACTOR,
            min(MAX_ASYMMETRIC_EDGE_FACTOR, UNIT_BOUND + edge_shift),
        )
        return float(base_mult * buy_edge), float(base_mult * sell_edge)

    def _calculate_cliff_zone_shares(
        self,
        theo_shares: float,
        active_cap: float,
        raw_sentiment: float,
        smoothed_sentiment: float,
        effective_signal: float,
        proximity: float,
    ) -> float:
        """
        Adjusts share targets in the Super-Delta Cliff Zone (Delta > 1.0x cap).

        Why: Gently trims excess shares above 1.0x conversion only on severe
        negative news to reduce knock-in whipsaw without leaving the book exposed.
        """
        excess_super_shares = theo_shares - active_cap

        if (
            effective_signal <= CLIFF_BEARISH_ACTIVATION_THRESHOLD
            and not self._is_bearish_news_recovering(
                raw_sentiment, smoothed_sentiment
            )
        ):
            threshold_mag = abs(CLIFF_BEARISH_ACTIVATION_THRESHOLD)
            bearish_excess = (abs(effective_signal) - threshold_mag) / (
                UNIT_BOUND - threshold_mag
            )
            retention = max(
                MIN_CLIFF_EXCESS_RETENTION,
                UNIT_BOUND
                - (self._cliff_dampening_beta * bearish_excess * proximity),
            )
            return active_cap + (excess_super_shares * retention)

        if effective_signal > ZERO_FLOAT:
            rebound_mult = min(
                MAX_SUPER_DELTA_MULTIPLIER,
                UNIT_BOUND + (DEFAULT_CLIFF_BULL_REBOUND_BOOST * effective_signal),
            )
            return theo_shares * rebound_mult

        return theo_shares

    def adjust_single_asset_hedge(
        self,
        theoretical_cash_delta: float,
        spot_price: float,
        initial_spot: float,
        barrier_level: float,
        nominal_value: float,
        raw_sentiment_score: float,
        previous_smoothed_sentiment: Optional[float] = None,
        previous_baseline_sentiment: Optional[float] = None,
        barrier_already_breached: bool = False,
        effective_conversion_cap: Optional[float] = None,
    ) -> SentimentHedgeAdjustment:
        """
        Computes the regime-aware target share hedge for one underlying stock.

        Why: Routes each day into the knocked-in, sub-conversion, or Super-Delta
        cliff regime and applies the corresponding sentiment adjustment rule.
        """
        if spot_price <= ZERO_FLOAT or initial_spot <= ZERO_FLOAT:
            raise ValueError(
                "Spot and initial reference prices must be strictly positive."
            )
        if nominal_value <= ZERO_FLOAT:
            raise ValueError("Nominal value must be strictly positive.")

        smoothed_sentiment = self.update_smoothed_sentiment(
            daily_raw_score=raw_sentiment_score,
            previous_smoothed_score=previous_smoothed_sentiment,
        )
        baseline_sentiment = self.update_baseline_sentiment(
            daily_raw_score=raw_sentiment_score,
            previous_baseline_score=previous_baseline_sentiment,
        )
        effective_signal = self.compute_effective_sentiment_signal(
            smoothed_sentiment=smoothed_sentiment,
            baseline_sentiment=baseline_sentiment,
        )
        proximity = self._compute_barrier_proximity(
            spot_price=spot_price,
            initial_spot=initial_spot,
            barrier_level=barrier_level,
        )

        full_conversion_ratio = nominal_value / initial_spot
        active_cap = (
            effective_conversion_cap
            if effective_conversion_cap is not None
            else full_conversion_ratio
        )
        theo_shares = (abs(theoretical_cash_delta) * nominal_value) / spot_price

        # Regime 0: Knocked-in (now behaves like a standard put, capped at 1.0x)
        if barrier_already_breached or spot_price <= barrier_level:
            capped_shares = min(theo_shares, active_cap)
            adj_delta = -(capped_shares * spot_price) / nominal_value
            return SentimentHedgeAdjustment(
                raw_sentiment_score=raw_sentiment_score,
                smoothed_sentiment_score=smoothed_sentiment,
                barrier_proximity=UNIT_BOUND,
                conversion_ratio_shares=active_cap,
                theoretical_cash_delta=theoretical_cash_delta,
                adjusted_cash_delta=adj_delta,
                theoretical_shares=theo_shares,
                adjusted_shares=capped_shares,
                active_regime=REGIME_KNOCKED_IN,
                baseline_sentiment_score=baseline_sentiment,
                effective_sentiment_signal=effective_signal,
            )

        # Regime 1: Sub-Conversion Zone (theoretical hedge <= 1.0x conversion cap)
        if theo_shares <= active_cap:
            adj_shares = self._calculate_sub_conversion_shares(
                theo_shares=theo_shares,
                active_cap=active_cap,
                raw_sentiment=raw_sentiment_score,
                smoothed_sentiment=smoothed_sentiment,
                effective_signal=effective_signal,
                eff_proximity=proximity,
            )
            active_regime = REGIME_SUB_CONVERSION
        # Regime 2: Super-Delta Cliff Zone (theoretical hedge > 1.0x conversion cap)
        else:
            adj_shares = self._calculate_cliff_zone_shares(
                theo_shares=theo_shares,
                active_cap=active_cap,
                raw_sentiment=raw_sentiment_score,
                smoothed_sentiment=smoothed_sentiment,
                effective_signal=effective_signal,
                proximity=proximity,
            )
            active_regime = REGIME_SUPER_DELTA_CLIFF

        adj_cash_delta = -(adj_shares * spot_price) / nominal_value

        return SentimentHedgeAdjustment(
            raw_sentiment_score=raw_sentiment_score,
            smoothed_sentiment_score=smoothed_sentiment,
            barrier_proximity=proximity,
            conversion_ratio_shares=active_cap,
            theoretical_cash_delta=theoretical_cash_delta,
            adjusted_cash_delta=adj_cash_delta,
            theoretical_shares=theo_shares,
            adjusted_shares=adj_shares,
            active_regime=active_regime,
            baseline_sentiment_score=baseline_sentiment,
            effective_sentiment_signal=effective_signal,
        )

    def adjust_basket_hedges(
        self,
        theoretical_cash_deltas: Sequence[float],
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        nominal_value: float,
        raw_sentiment_scores: Sequence[float],
        previous_smoothed_sentiments: Optional[Sequence[float]] = None,
        previous_baseline_sentiments: Optional[Sequence[float]] = None,
        barrier_already_breached: bool = False,
    ) -> List[SentimentHedgeAdjustment]:
        """
        Applies regime-aware FinGPT adjustments to every stock in a BRC basket.

        Why: Allocates the basket conversion cap across stocks proportionally when
        combined Delta exceeds 1.0x, then adjusts each stock using its own news.
        """
        num_assets = len(theoretical_cash_deltas)
        expected_lengths = (
            len(spot_prices),
            len(initial_spots),
            len(barrier_levels),
            len(raw_sentiment_scores),
        )
        if any(length != num_assets for length in expected_lengths):
            raise ValueError(
                "All basket input sequences must have identical length."
            )

        prev_list = (
            list(previous_smoothed_sentiments)
            if previous_smoothed_sentiments is not None
            else [None] * num_assets
        )
        prev_base_list = (
            list(previous_baseline_sentiments)
            if previous_baseline_sentiments is not None
            else [None] * num_assets
        )

        standalone_ratios = [nominal_value / s0 for s0 in initial_spots]
        theo_share_list = [
            (abs(d) * nominal_value) / sp
            for d, sp in zip(theoretical_cash_deltas, spot_prices)
        ]
        conv_weights = [
            sh / ratio for sh, ratio in zip(theo_share_list, standalone_ratios)
        ]
        total_basket_weight = sum(conv_weights)

        adjustments: List[SentimentHedgeAdjustment] = []
        for idx in range(num_assets):
            if total_basket_weight > UNIT_BOUND and conv_weights[idx] > ZERO_FLOAT:
                leg_share_of_basket = conv_weights[idx] / total_basket_weight
                effective_cap = standalone_ratios[idx] * leg_share_of_basket
            else:
                effective_cap = standalone_ratios[idx]

            adj = self.adjust_single_asset_hedge(
                theoretical_cash_delta=theoretical_cash_deltas[idx],
                spot_price=spot_prices[idx],
                initial_spot=initial_spots[idx],
                barrier_level=barrier_levels[idx],
                nominal_value=nominal_value,
                raw_sentiment_score=raw_sentiment_scores[idx],
                previous_smoothed_sentiment=prev_list[idx],
                previous_baseline_sentiment=prev_base_list[idx],
                barrier_already_breached=barrier_already_breached,
                effective_conversion_cap=effective_cap,
            )
            adjustments.append(adj)

        return adjustments