"""
Module: src.hedging.portfolio_hedger
Description: Simulates daily sell-side dynamic hedging for single- and
             multi-asset BRC contracts, tracking share positions, cash
             interest, dividends, transaction costs, no-trade bands, and PnL.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.data.market_data import TRADING_DAYS_PER_YEAR
from src.hedging.greeks_calculator import GreeksCalculator
from src.hedging.sentiment_engine import (
    NEUTRAL_SENTIMENT_SCORE,
    SentimentHedgeAdjustment,
    SentimentHedgingEngine,
)

# Transaction cost, rebalancing, and accounting constants
DEFAULT_TRANSACTION_COST_BPS = 10.0  # 10 bps (0.10%) per dollar traded
BPS_DIVISOR = 10_000.0
PERCENT_MULTIPLIER = 100.0
ZERO_FLOAT = 0.0
UNIT_CORRELATION = 1.0
MIN_SPOT_EPSILON = 1e-4
RESIDUAL_SHARE_UNWIND_THRESHOLD = 1e-4
MIN_REMAINING_TENOR_YEARS = 1.0 / float(TRADING_DAYS_PER_YEAR)
CALLED_REGIME_LABEL = "EARLY_CALLED_UNWOUND"


@dataclass(frozen=True)
class DailyHedgingStepRecord:
    """
    Stores one trading day's hedge positions, costs, and mark-to-market PnL.

    Why: Allows detailed plotting and inspection of how share holdings,
    transaction costs, and cumulative PnL evolve over the contract life.
    """

    date: str
    spot_price: float
    moneyness_pct: float
    brc_fair_value_usd: float
    dip_asset_usd: float
    raw_sentiment: float
    smoothed_sentiment: float
    active_regime: str
    target_shares: float
    traded_shares: float
    transaction_cost_usd: float
    hedge_portfolio_usd: float
    net_hedging_pnl_usd: float


@dataclass(frozen=True)
class HedgingBacktestSummary:
    """
    Summarizes terminal PnL, risk metrics, and total costs for one backtest run.

    Why: Provides a consistent structure for comparing classical Black-Scholes
    delta hedging against FinGPT-enhanced strategies.
    """

    strategy_name: str
    terminal_hedging_pnl_usd: float
    pnl_volatility_usd: float
    max_drawdown_usd: float
    total_transaction_costs_usd: float
    total_shares_traded: float
    barrier_breached: bool
    daily_records: List[DailyHedgingStepRecord]


class SellSidePortfolioHedger:
    """
    Simulates a self-financing sell-side hedge portfolio for a BRC contract.

    Why: Measures how FinGPT news sentiment and adaptive no-trade bands affect
    hedging PnL, risk, and transaction costs compared to standard delta hedging.
    """

    def __init__(
        self,
        greeks_calculator: GreeksCalculator,
        sentiment_engine: Optional[SentimentHedgingEngine] = None,
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        no_trade_band_ratio: float = ZERO_FLOAT,
    ) -> None:
        if transaction_cost_bps < ZERO_FLOAT:
            raise ValueError("Transaction cost basis points cannot be negative.")
        if no_trade_band_ratio < ZERO_FLOAT:
            raise ValueError("No-trade band ratio cannot be negative.")

        self._calculator = greeks_calculator
        self._sentiment_engine = sentiment_engine or SentimentHedgingEngine()
        self._tc_rate = transaction_cost_bps / BPS_DIVISOR
        self._no_trade_band_ratio = float(no_trade_band_ratio)

    @staticmethod
    def _validate_basket_inputs(
        dates: Sequence[str],
        spot_matrix: Sequence[Sequence[float]],
        risk_free_rates: Sequence[float],
        volatility_matrix: Sequence[Sequence[float]],
        remaining_tenors: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        dividend_yields: Sequence[float],
        nominal_value: float,
    ) -> None:
        """
        Checks that all time-series and basket parameter sequences align properly.

        Why: Catches misaligned input arrays before starting daily simulations.
        """
        num_steps = len(dates)
        if num_steps == 0:
            raise ValueError("Backtest date sequence cannot be empty.")

        series_lengths = (
            len(spot_matrix),
            len(risk_free_rates),
            len(volatility_matrix),
            len(remaining_tenors),
        )
        if any(length != num_steps for length in series_lengths):
            raise ValueError(
                "All time-series inputs must match the length of dates."
            )

        num_assets = len(initial_spots)
        if num_assets == 0:
            raise ValueError("At least one underlying asset is required.")
        if len(barrier_levels) != num_assets or len(dividend_yields) != num_assets:
            raise ValueError(
                "Barrier and dividend sequences must match asset count."
            )
        if nominal_value <= ZERO_FLOAT:
            raise ValueError("Nominal value must be strictly positive.")

    @staticmethod
    def _compute_risk_metrics(pnl_series: np.ndarray) -> Tuple[float, float]:
        """
        Computes annualized PnL volatility and maximum drawdown from daily PnL.

        Why: Summarizes hedging tracking stability alongside peak-to-trough loss.
        """
        if len(pnl_series) > 2:
            pnl_diffs = np.diff(pnl_series)
            pnl_vol = float(
                np.std(pnl_diffs, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
            )
        elif len(pnl_series) == 2:
            pnl_vol = float(
                abs(pnl_series[1] - pnl_series[0])
                * np.sqrt(TRADING_DAYS_PER_YEAR)
            )
        else:
            pnl_vol = ZERO_FLOAT

        running_peak = np.maximum.accumulate(pnl_series)
        max_dd = float(np.min(pnl_series - running_peak))
        return pnl_vol, max_dd

    @staticmethod
    def _accrue_overnight_carry(
        cash_balance: float,
        current_shares: Sequence[float],
        prev_spots: Sequence[float],
        dividend_yields: Sequence[float],
        rf_rate: float,
        dt_step: float,
    ) -> float:
        """
        Accrues overnight cash interest and dividend income on held shares.

        Why: Keeps the replication portfolio strictly self-financing across days.
        """
        updated_cash = cash_balance * float(np.exp(rf_rate * dt_step))
        dividend_income = sum(
            current_shares[idx]
            * float(prev_spots[idx])
            * dividend_yields[idx]
            * dt_step
            for idx in range(len(current_shares))
        )
        return updated_cash + dividend_income

    def _apply_no_trade_band(
        self,
        step_idx: int,
        desired_shares: float,
        current_shares: float,
        conversion_ratio: float,
        use_sentiment_overlay: bool,
        band_multiplier: float = UNIT_CORRELATION,
        sell_band_multiplier: Optional[float] = None,
    ) -> float:
        """
        Applies Whalley-Wilmott edge-of-band rebalancing with optional asymmetry.

        Why: Avoids small, expensive daily trades inside the band and trades only
        to the nearest band edge when holdings drift too far from target.
        """
        if (
            step_idx == 0
            or not use_sentiment_overlay
            or self._no_trade_band_ratio <= ZERO_FLOAT
        ):
            return desired_shares

        if desired_shares < RESIDUAL_SHARE_UNWIND_THRESHOLD:
            return ZERO_FLOAT

        buy_mult = max(ZERO_FLOAT, float(band_multiplier))
        sell_mult = max(
            ZERO_FLOAT,
            float(
                sell_band_multiplier
                if sell_band_multiplier is not None
                else band_multiplier
            ),
        )

        buy_half_width = conversion_ratio * self._no_trade_band_ratio * buy_mult
        sell_half_width = conversion_ratio * self._no_trade_band_ratio * sell_mult

        if desired_shares > current_shares + buy_half_width:
            return max(ZERO_FLOAT, desired_shares - buy_half_width)
        if desired_shares < current_shares - sell_half_width:
            return max(ZERO_FLOAT, desired_shares + sell_half_width)
        return current_shares

    def _compute_daily_target_shares(
        self,
        step_idx: int,
        adjustments: Sequence[SentimentHedgeAdjustment],
        current_shares: Sequence[float],
        conv_ratios: Sequence[float],
        use_sentiment_overlay: bool,
    ) -> List[float]:
        """Computes post-band target share holdings for every stock in the basket."""
        target_shares_list: List[float] = []

        for a_idx, adj in enumerate(adjustments):
            desired_sh = (
                adj.adjusted_shares
                if use_sentiment_overlay
                else adj.theoretical_shares
            )
            if use_sentiment_overlay:
                buy_mult, sell_mult = (
                    self._sentiment_engine.compute_asymmetric_band_multipliers(
                        smoothed_sentiment=adj.smoothed_sentiment_score,
                        barrier_proximity=adj.barrier_proximity,
                        raw_sentiment=adj.raw_sentiment_score,
                        effective_signal=adj.effective_sentiment_signal,
                        active_regime=adj.active_regime,
                    )
                )
            else:
                buy_mult = UNIT_CORRELATION
                sell_mult = UNIT_CORRELATION

            target_sh = self._apply_no_trade_band(
                step_idx=step_idx,
                desired_shares=desired_sh,
                current_shares=current_shares[a_idx],
                conversion_ratio=conv_ratios[a_idx],
                use_sentiment_overlay=use_sentiment_overlay,
                band_multiplier=buy_mult,
                sell_band_multiplier=sell_mult,
            )
            target_shares_list.append(target_sh)

        return target_shares_list

    def _execute_rebalance_trades(
        self,
        current_shares: List[float],
        target_shares: Sequence[float],
        spots: Sequence[float],
        cash_balance: float,
    ) -> Tuple[float, float, float]:
        """
        Executes share trades, deducts transaction costs, and updates holdings.

        Why: Buying shares reduces cash and selling shares adds cash, with
        proportional execution costs deducted on every trade.
        """
        step_tc_usd = ZERO_FLOAT
        step_traded_shares = ZERO_FLOAT

        for a_idx in range(len(current_shares)):
            diff_sh = target_shares[a_idx] - current_shares[a_idx]
            tc_i = abs(diff_sh) * spots[a_idx] * self._tc_rate

            cash_balance -= (diff_sh * spots[a_idx]) + tc_i
            current_shares[a_idx] = target_shares[a_idx]

            step_tc_usd += tc_i
            step_traded_shares += abs(diff_sh)

        return cash_balance, step_tc_usd, step_traded_shares

    def run_single_asset_backtest(
        self,
        strategy_name: str,
        dates: Sequence[str],
        spot_prices: Sequence[float],
        risk_free_rates: Sequence[float],
        volatilities: Sequence[float],
        remaining_tenors: Sequence[float],
        initial_spot: float,
        barrier_level: float,
        dividend_yield: float,
        coupon_rate: float,
        nominal_value: float,
        daily_sentiments: Optional[Sequence[float]] = None,
        use_sentiment_overlay: bool = False,
        early_call_date: Optional[str] = None,
    ) -> HedgingBacktestSummary:
        """
        Runs a single-stock hedging backtest by delegating to the basket engine.

        Why: Ensures single-asset and multi-asset contracts share identical
        accounting and transaction cost logic.
        """
        spot_matrix = [[float(spot)] for spot in spot_prices]
        vol_matrix = [[float(vol)] for vol in volatilities]
        sentiment_matrix = (
            [[float(score)] for score in daily_sentiments]
            if daily_sentiments is not None
            else None
        )
        unit_corr = np.array([[UNIT_CORRELATION]], dtype=float)

        return self.run_basket_backtest(
            strategy_name=strategy_name,
            dates=dates,
            spot_matrix=spot_matrix,
            risk_free_rates=risk_free_rates,
            volatility_matrix=vol_matrix,
            remaining_tenors=remaining_tenors,
            initial_spots=[float(initial_spot)],
            barrier_levels=[float(barrier_level)],
            dividend_yields=[float(dividend_yield)],
            correlation_matrix=unit_corr,
            coupon_rate=coupon_rate,
            nominal_value=nominal_value,
            daily_sentiment_matrix=sentiment_matrix,
            use_sentiment_overlay=use_sentiment_overlay,
            early_call_date=early_call_date,
        )

    def run_basket_backtest(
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
        daily_sentiment_matrix: Optional[Sequence[Sequence[float]]] = None,
        use_sentiment_overlay: bool = False,
        early_call_date: Optional[str] = None,
    ) -> HedgingBacktestSummary:
        """
        Runs a daily sell-side dynamic hedging simulation for a 1-3 stock BRC.

        Why: Tracks a self-financing Long DIP + Long Equity replication book
        across knock-ins, early redemptions, and daily rebalancing costs.
        """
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
        sent_matrix = (
            daily_sentiment_matrix
            if daily_sentiment_matrix is not None
            else [[NEUTRAL_SENTIMENT_SCORE] * num_assets for _ in range(num_steps)]
        )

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
            raw_sents = [float(x) for x in sent_matrix[idx]]
            is_called = (
                early_call_date is not None and dates[idx] >= early_call_date
            )

            if not is_called and any(
                s <= b for s, b in zip(spots, barrier_levels)
            ):
                barrier_breached = True

            # 1. Accrue overnight cash interest and equity dividends
            was_previously_called = (
                idx > 0
                and early_call_date is not None
                and dates[idx - 1] >= early_call_date
            )
            if idx > 0 and not was_previously_called:
                dt_step = max(
                    dt_floor,
                    float(remaining_tenors[idx - 1]) - float(remaining_tenors[idx]),
                )
                cash_balance = self._accrue_overnight_carry(
                    cash_balance=cash_balance,
                    current_shares=current_shares,
                    prev_spots=spot_matrix[idx - 1],
                    dividend_yields=dividend_yields,
                    rf_rate=rf_rate,
                    dt_step=dt_step,
                )

            # 2. Value the option leg and determine target share holdings
            if is_called:
                # Unwind the option leg at MtM on the exact call date to avoid a PnL jump
                if idx > 0 and not was_previously_called:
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

                active_sents = (
                    raw_sents
                    if use_sentiment_overlay
                    else [NEUTRAL_SENTIMENT_SCORE] * num_assets
                )
                adjustments = self._sentiment_engine.adjust_basket_hedges(
                    theoretical_cash_deltas=greeks.deltas,
                    spot_prices=spots,
                    initial_spots=initial_spots,
                    barrier_levels=barrier_levels,
                    nominal_value=nominal_value,
                    raw_sentiment_scores=active_sents,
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

                target_shares_list = self._compute_daily_target_shares(
                    step_idx=idx,
                    adjustments=adjustments,
                    current_shares=current_shares,
                    conv_ratios=conv_ratios,
                    use_sentiment_overlay=use_sentiment_overlay,
                )

            # 3. Execute rebalancing trades and accumulate transaction costs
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

            # 4. Compute mark-to-market replication PnL
            equity_market_value = sum(
                sh * sp for sh, sp in zip(current_shares, spots)
            )
            hedge_portfolio_usd = cash_balance + equity_market_value
            net_pnl_usd = hedge_portfolio_usd + dip_asset_usd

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
                    hedge_portfolio_usd=hedge_portfolio_usd,
                    net_hedging_pnl_usd=net_pnl_usd,
                )
            )

        pnl_series = np.array(
            [r.net_hedging_pnl_usd for r in records], dtype=float
        )
        pnl_vol, max_dd = self._compute_risk_metrics(pnl_series)

        return HedgingBacktestSummary(
            strategy_name=strategy_name,
            terminal_hedging_pnl_usd=float(pnl_series[-1]),
            pnl_volatility_usd=pnl_vol,
            max_drawdown_usd=max_dd,
            total_transaction_costs_usd=cumulative_tc,
            total_shares_traded=cumulative_turnover,
            barrier_breached=barrier_breached,
            daily_records=records,
        )