"""
Module: src.pricing.lifecycle_analyzer
Description: Tracks the daily secondary-market value, barrier breaches, coupon
             payments, option Greeks (Delta, Gamma, Vega, Theta, Vanna), and
             spot-volatility stress matrix of an issued BRC contract.
"""

from dataclasses import dataclass
from datetime import date
from math import erf, exp, log, sqrt
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.market_data import HistoricalAssetData
from src.data.product_models import BrcType, StructuredBrcTerms

# Calendar, price scale, and numerical floor constants
DEFAULT_NOMINAL_VALUE = 1000.0
TRADING_DAYS_PER_YEAR = 252.0
CALENDAR_DAYS_PER_YEAR = 365.0
PERCENT_MULTIPLIER = 100.0
PAR_PERCENT = 100.0
UNIT_STRIKE_NORM = 1.0
ZERO_FLOAT = 0.0
MIN_TIME_TO_MATURITY = 1.0 / (TRADING_DAYS_PER_YEAR * 4.0)
MIN_VOLATILITY_FLOOR = 0.05
MIN_POSITIVE_RATIO = 1e-6
MIN_BARRIER_SPOT_RATIO = 1e-4
MAX_BARRIER_EXPONENT = 10.0

# Finite-difference step sizes for numerical Greeks
SPOT_REL_BUMP = 0.01
MIN_SPOT_ABS_BUMP = 0.002
MIN_BUMPED_SPOT = 0.05
VOL_ABS_BUMP = 0.01
TIME_DECAY_STEP = 1.0 / CALENDAR_DAYS_PER_YEAR

# Lifecycle volatility blending and early redemption thresholds
ISSUANCE_VOL_BLEND_WEIGHT = 0.65
DYNAMIC_VOL_BLEND_WEIGHT = 0.35
WORST_OF_LIFECYCLE_VOL_BONUS = 0.065
AUTOCALL_REDEMPTION_LEVEL = 1.00
TRIGGER_REDEMPTION_LEVEL = 0.94
CALLABLE_REDEMPTION_LEVEL = 1.02

# Coupon frequency and stress-matrix defaults
QUARTERLY_PAYMENTS_PER_YEAR = 4
SEMIANNUAL_PAYMENTS_PER_YEAR = 2
ANNUAL_PAYMENTS_PER_YEAR = 1
MIN_STRESS_SPOT_NORM = 0.10
DEFAULT_SPOT_SHOCKS_PCT: Tuple[float, ...] = (-20.0, -10.0, -5.0, 0.0, 5.0, 10.0)
DEFAULT_VOL_SHOCKS_PCT: Tuple[float, ...] = (-5.0, 0.0, 5.0, 10.0)


@dataclass(frozen=True)
class OptionGreeksSnapshot:
    """
    Stores Delta, Gamma, Vega, Theta, and Vanna for a single trading day.

    Why: Allows the UI to switch cleanly between investor (Long BRC) and
    issuer (hedging desk) risk perspectives.
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    vanna: float


@dataclass(frozen=True)
class LifecycleEvaluationResult:
    """
    Holds the daily lifecycle DataFrame and latest summary metrics for a BRC.

    Why: Bundles all data needed for lifecycle charts, KPI cards, and stress
    tests into one immutable result object.
    """

    contract: StructuredBrcTerms
    history_df: pd.DataFrame
    current_date: date
    current_dirty_price_pct: float
    current_clean_price_pct: float
    current_dip_value_pct: float
    current_bond_floor_pct: float
    cumulative_coupons_paid_pct: float
    total_return_pct: float
    worst_of_ticker: str
    worst_of_perf_pct: float
    barrier_distance_pct: float
    is_knocked_in: bool
    knock_in_date: Optional[date]
    is_called_early: bool
    early_call_date: Optional[date]
    brc_greeks: OptionGreeksSnapshot
    dip_greeks: OptionGreeksSnapshot


class BrcLifecycleAnalyzer:
    """
    Evaluates daily mark-to-market BRC prices and Greeks over the contract life.

    Why: Uses closed-form barrier option formulas (Reiner & Rubinstein, 1991)
    so 250-500 trading days and full Greeks can be computed interactively
    without waiting for repeated Monte Carlo runs.
    """

    def __init__(self, nominal_value: float = DEFAULT_NOMINAL_VALUE) -> None:
        if nominal_value <= ZERO_FLOAT:
            raise ValueError("nominal_value must be strictly positive.")
        self._nominal_value = nominal_value

    @staticmethod
    def _normal_cdf(x: float) -> float:
        """Computes the standard normal cumulative distribution function N(x)."""
        return 0.5 * (1.0 + erf(x / sqrt(2.0)))

    @staticmethod
    def _resolve_payments_per_year(frequency: str) -> int:
        """Converts a coupon frequency string to integer payments per year."""
        freq_clean = frequency.lower().strip()
        if freq_clean == "quarterly":
            return QUARTERLY_PAYMENTS_PER_YEAR
        if freq_clean in ("semiannually", "semi-annually"):
            return SEMIANNUAL_PAYMENTS_PER_YEAR
        return ANNUAL_PAYMENTS_PER_YEAR

    def _build_coupon_schedule(
        self,
        contract: StructuredBrcTerms,
    ) -> List[Tuple[date, float]]:
        """
        Builds the list of scheduled coupon dates and payment amounts (% of par).

        Why: Required to separate clean vs. dirty secondary-market prices and
        track cumulative coupons paid up to any date.
        """
        payments_per_year = self._resolve_payments_per_year(
            contract.coupon_frequency
        )
        total_periods = max(
            1, int(round(contract.tenor_years * payments_per_year))
        )
        coupon_per_period_pct = (
            contract.coupon_rate * PERCENT_MULTIPLIER
        ) / float(payments_per_year)

        start_ts = pd.Timestamp(contract.initial_fixing_date)
        end_ts = pd.Timestamp(contract.final_fixing_date)
        total_days = max(1, (end_ts - start_ts).days)

        schedule: List[Tuple[date, float]] = []
        for k in range(1, total_periods + 1):
            offset_days = int(round((k / float(total_periods)) * total_days))
            pay_date = (start_ts + pd.Timedelta(days=offset_days)).date()
            schedule.append((pay_date, coupon_per_period_pct))

        return schedule

    def compute_vanilla_put_pct(
        self,
        spot_norm: float,
        strike_norm: float,
        time_to_maturity: float,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
    ) -> float:
        """
        Prices a standard European put option (as a fraction of nominal) via Black-Scholes.

        Why: Once the knock-in barrier is touched, the embedded Down-and-In Put
        permanently behaves like a standard put struck at 100%.
        """
        if time_to_maturity <= MIN_TIME_TO_MATURITY:
            return max(ZERO_FLOAT, strike_norm - spot_norm)

        vol = max(MIN_VOLATILITY_FLOOR, volatility)
        sqrt_t = sqrt(time_to_maturity)
        d1 = (
            log(max(MIN_POSITIVE_RATIO, spot_norm / strike_norm))
            + (risk_free_rate - dividend_yield + 0.5 * (vol ** 2))
            * time_to_maturity
        ) / (vol * sqrt_t)
        d2 = d1 - vol * sqrt_t

        put_val = (
            strike_norm
            * exp(-risk_free_rate * time_to_maturity)
            * self._normal_cdf(-d2)
            - spot_norm
            * exp(-dividend_yield * time_to_maturity)
            * self._normal_cdf(-d1)
        )
        return max(ZERO_FLOAT, float(put_val))

    def compute_down_and_in_put_pct(
        self,
        spot_norm: float,
        strike_norm: float,
        barrier_norm: float,
        time_to_maturity: float,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
        already_knocked_in: bool = False,
    ) -> float:
        """
        Prices a continuous Down-and-In Put option using the Reiner-Rubinstein formula.

        Why: Gives fast, smooth daily option values that allow accurate finite-
        difference calculation of Gamma and Vanna near the barrier.
        """
        if already_knocked_in or spot_norm <= barrier_norm:
            return self.compute_vanilla_put_pct(
                spot_norm=spot_norm,
                strike_norm=strike_norm,
                time_to_maturity=time_to_maturity,
                risk_free_rate=risk_free_rate,
                dividend_yield=dividend_yield,
                volatility=volatility,
            )

        if time_to_maturity <= MIN_TIME_TO_MATURITY:
            return ZERO_FLOAT

        vol = max(MIN_VOLATILITY_FLOOR, volatility)
        var = vol ** 2
        sqrt_t = sqrt(time_to_maturity)

        mu = (risk_free_rate - dividend_yield - 0.5 * var) / var
        lam = 1.0 + mu

        x1 = log(spot_norm / barrier_norm) / (vol * sqrt_t) + lam * vol * sqrt_t
        y = (
            log((barrier_norm ** 2) / (spot_norm * strike_norm)) / (vol * sqrt_t)
            + lam * vol * sqrt_t
        )
        y1 = log(barrier_norm / spot_norm) / (vol * sqrt_t) + lam * vol * sqrt_t

        df_r = exp(-risk_free_rate * time_to_maturity)
        df_q = exp(-dividend_yield * time_to_maturity)

        # Cap power exponents to avoid overflow when spot is far above the barrier
        ratio_h_s = max(MIN_BARRIER_SPOT_RATIO, min(1.0, barrier_norm / spot_norm))
        pow_2lam = ratio_h_s ** max(
            -MAX_BARRIER_EXPONENT, min(MAX_BARRIER_EXPONENT, 2.0 * lam)
        )
        pow_2lam_m2 = ratio_h_s ** max(
            -MAX_BARRIER_EXPONENT, min(MAX_BARRIER_EXPONENT, 2.0 * lam - 2.0)
        )

        term_1 = -spot_norm * df_q * self._normal_cdf(-x1)
        term_2 = strike_norm * df_r * self._normal_cdf(-x1 + vol * sqrt_t)
        term_3 = spot_norm * df_q * pow_2lam * (
            self._normal_cdf(y) - self._normal_cdf(y1)
        )
        term_4 = -strike_norm * df_r * pow_2lam_m2 * (
            self._normal_cdf(y - vol * sqrt_t)
            - self._normal_cdf(y1 - vol * sqrt_t)
        )

        dip_val = term_1 + term_2 + term_3 + term_4
        vanilla_cap = self.compute_vanilla_put_pct(
            spot_norm=spot_norm,
            strike_norm=strike_norm,
            time_to_maturity=time_to_maturity,
            risk_free_rate=risk_free_rate,
            dividend_yield=dividend_yield,
            volatility=volatility,
        )
        return float(np.clip(dip_val, ZERO_FLOAT, vanilla_cap))

    def calculate_finite_difference_greeks(
        self,
        spot_norm: float,
        strike_norm: float,
        barrier_norm: float,
        time_to_maturity: float,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
        already_knocked_in: bool,
    ) -> Tuple[OptionGreeksSnapshot, OptionGreeksSnapshot]:
        """
        Calculates Delta, Gamma, Vega, Theta, and Vanna using central differences.

        Why: Captures sharp risk spikes near the knock-in barrier for both the
        embedded Down-and-In Put and the overall BRC note.
        """
        ds = max(MIN_SPOT_ABS_BUMP, spot_norm * SPOT_REL_BUMP)
        dvol = VOL_ABS_BUMP
        spot_dn = max(MIN_BUMPED_SPOT, spot_norm - ds)
        vol_dn = max(MIN_VOLATILITY_FLOOR, volatility - dvol)

        p_mid = self.compute_down_and_in_put_pct(
            spot_norm,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility,
            already_knocked_in,
        )
        p_up = self.compute_down_and_in_put_pct(
            spot_norm + ds,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility,
            already_knocked_in,
        )
        p_dn = self.compute_down_and_in_put_pct(
            spot_dn,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility,
            already_knocked_in,
        )
        p_vol_up = self.compute_down_and_in_put_pct(
            spot_norm,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility + dvol,
            already_knocked_in,
        )
        p_vol_dn = self.compute_down_and_in_put_pct(
            spot_norm,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            vol_dn,
            already_knocked_in,
        )

        # Cross-derivative bumps for Vanna (sensitivity of Delta to volatility)
        p_up_vup = self.compute_down_and_in_put_pct(
            spot_norm + ds,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility + dvol,
            already_knocked_in,
        )
        p_up_vdn = self.compute_down_and_in_put_pct(
            spot_norm + ds,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            vol_dn,
            already_knocked_in,
        )
        p_dn_vup = self.compute_down_and_in_put_pct(
            spot_dn,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            volatility + dvol,
            already_knocked_in,
        )
        p_dn_vdn = self.compute_down_and_in_put_pct(
            spot_dn,
            strike_norm,
            barrier_norm,
            time_to_maturity,
            risk_free_rate,
            dividend_yield,
            vol_dn,
            already_knocked_in,
        )
        p_time_next = self.compute_down_and_in_put_pct(
            spot_norm,
            strike_norm,
            barrier_norm,
            max(ZERO_FLOAT, time_to_maturity - TIME_DECAY_STEP),
            risk_free_rate,
            dividend_yield,
            volatility,
            already_knocked_in,
        )

        dip_delta = (p_up - p_dn) / (2.0 * ds)
        dip_gamma = (p_up - 2.0 * p_mid + p_dn) / (ds ** 2)
        dip_vega = (p_vol_up - p_vol_dn) / 2.0
        dip_theta = p_time_next - p_mid
        dip_vanna = (p_up_vup - p_up_vdn - p_dn_vup + p_dn_vdn) / (
            4.0 * ds * dvol
        )

        dip_greeks = OptionGreeksSnapshot(
            delta=round(float(dip_delta), 4),
            gamma=round(float(dip_gamma), 4),
            vega=round(float(dip_vega * PERCENT_MULTIPLIER), 4),
            theta=round(float(dip_theta * PERCENT_MULTIPLIER), 4),
            vanna=round(float(dip_vanna), 4),
        )

        # Investor is short the Down-and-In Put, so BRC Greeks have the opposite sign
        brc_greeks = OptionGreeksSnapshot(
            delta=round(float(-dip_delta), 4),
            gamma=round(float(-dip_gamma), 4),
            vega=round(float(-dip_vega * PERCENT_MULTIPLIER), 4),
            theta=round(float(-dip_theta * PERCENT_MULTIPLIER), 4),
            vanna=round(float(-dip_vanna), 4),
        )
        return brc_greeks, dip_greeks

    @staticmethod
    def _align_trading_calendar(
        contract: StructuredBrcTerms,
        asset_map: Dict[str, HistoricalAssetData],
        start_ts: pd.Timestamp,
        cutoff_ts: pd.Timestamp,
    ) -> pd.DatetimeIndex:
        """Finds common trading dates across all basket stocks in [start_ts, cutoff_ts]."""
        date_index: Optional[pd.DatetimeIndex] = None
        for u in contract.underlyings:
            df_u = asset_map[u.ticker].prices
            slice_idx = df_u.loc[
                (df_u.index >= start_ts) & (df_u.index <= cutoff_ts)
            ].index
            date_index = (
                slice_idx
                if date_index is None
                else date_index.intersection(slice_idx)
            )

        if date_index is None or date_index.empty:
            first_df = asset_map[contract.underlyings[0].ticker].prices
            return first_df.loc[first_df.index <= start_ts].tail(1).index

        return date_index

    @staticmethod
    def _is_early_redemption_triggered(
        product_type: BrcType,
        worst_perf: float,
        knocked_in_so_far: bool,
    ) -> bool:
        """Checks whether an early call or autocall triggers on an observation date."""
        if product_type == BrcType.AUTOCALLABLE:
            return worst_perf >= AUTOCALL_REDEMPTION_LEVEL
        if product_type == BrcType.TRIGGER:
            return worst_perf >= TRIGGER_REDEMPTION_LEVEL
        if product_type == BrcType.CALLABLE:
            return not knocked_in_so_far and worst_perf >= CALLABLE_REDEMPTION_LEVEL
        return False

    @staticmethod
    def _calculate_accrued_coupon_pct(
        contract: StructuredBrcTerms,
        coupon_schedule: Sequence[Tuple[date, float]],
        current_date: date,
    ) -> float:
        """Computes accrued coupon (% of nominal) since the last coupon date."""
        prev_coupon_dates = [dt for dt, _ in coupon_schedule if dt <= current_date]
        last_cpn_dt = (
            prev_coupon_dates[-1]
            if prev_coupon_dates
            else contract.initial_fixing_date
        )
        accrued_years = max(0, (current_date - last_cpn_dt).days) / CALENDAR_DAYS_PER_YEAR
        return contract.coupon_rate * PERCENT_MULTIPLIER * accrued_years

    def evaluate_contract_lifecycle(
        self,
        contract: StructuredBrcTerms,
        assets_data: Sequence[HistoricalAssetData],
        valuation_end_date: Optional[str | date] = None,
    ) -> LifecycleEvaluationResult:
        """
        Simulates the daily historical lifecycle of an issued BRC contract.

        Why: Tracks worst-of performance, knock-in events, early calls, clean and
        dirty secondary-market prices, and daily option Greeks.
        """
        start_ts = pd.Timestamp(contract.initial_fixing_date)
        maturity_ts = pd.Timestamp(contract.final_fixing_date)
        cutoff_ts = (
            min(maturity_ts, pd.Timestamp(valuation_end_date))
            if valuation_end_date is not None
            else maturity_ts
        )
        if cutoff_ts < start_ts:
            cutoff_ts = start_ts

        asset_map: Dict[str, HistoricalAssetData] = {
            a.ticker: a for a in assets_data
        }
        coupon_schedule = self._build_coupon_schedule(contract)
        coupon_dates_set = {dt for dt, _ in coupon_schedule[:-1]}
        basket_vol_bonus = (
            max(0, len(contract.underlyings) - 1) * WORST_OF_LIFECYCLE_VOL_BONUS
        )
        date_index = self._align_trading_calendar(
            contract, asset_map, start_ts, cutoff_ts
        )

        knocked_in_so_far = False
        knock_in_dt: Optional[date] = None
        called_early_so_far = False
        early_call_dt: Optional[date] = None

        rows: List[Dict[str, object]] = []
        zero_greeks = OptionGreeksSnapshot(0.0, 0.0, 0.0, 0.0, 0.0)
        last_brc_greeks = zero_greeks
        last_dip_greeks = zero_greeks

        for ts in date_index:
            curr_dt = ts.date()
            rem_days = max(0, (maturity_ts.date() - curr_dt).days)
            tau = rem_days / CALENDAR_DAYS_PER_YEAR

            perfs: Dict[str, float] = {}
            vols: Dict[str, float] = {}
            divs: Dict[str, float] = {}
            rf_today = contract.risk_free_rate

            for u in contract.underlyings:
                row_u = asset_map[u.ticker].prices.loc[ts]
                spot_t = float(row_u["Close"])
                perfs[u.ticker] = spot_t / max(MIN_POSITIVE_RATIO, u.reference_level)

                dyn_vol = float(
                    row_u.get("proxy_implied_volatility", u.annualized_volatility)
                )
                vols[u.ticker] = (
                    ISSUANCE_VOL_BLEND_WEIGHT * u.annualized_volatility
                    + DYNAMIC_VOL_BLEND_WEIGHT * dyn_vol
                )
                divs[u.ticker] = u.dividend_yield
                rf_today = float(row_u.get("risk_free_rate", rf_today))

            worst_ticker = min(perfs, key=lambda ticker: perfs[ticker])
            worst_perf = perfs[worst_ticker]
            barrier_ratio = contract.underlyings[0].barrier_percent

            if not called_early_so_far and worst_perf <= barrier_ratio:
                if not knocked_in_so_far:
                    knocked_in_so_far = True
                    knock_in_dt = curr_dt

            if (
                not called_early_so_far
                and curr_dt in coupon_dates_set
                and contract.product_type != BrcType.STANDARD
                and self._is_early_redemption_triggered(
                    contract.product_type, worst_perf, knocked_in_so_far
                )
            ):
                called_early_so_far = True
                early_call_dt = curr_dt

            paid_coupons_pct = sum(
                amt for dt, amt in coupon_schedule if dt <= curr_dt
            )

            if called_early_so_far:
                bond_floor_pct = PAR_PERCENT
                dip_val_pct = ZERO_FLOAT
                dirty_price_pct = PAR_PERCENT
                clean_price_pct = PAR_PERCENT
                brc_greeks = zero_greeks
                dip_greeks = zero_greeks
            else:
                zcb_pv_pct = PAR_PERCENT * exp(-rf_today * tau)
                rem_coupons_pv_pct = sum(
                    amt_pct
                    * exp(-rf_today * (max(0, (pay_dt - curr_dt).days) / CALENDAR_DAYS_PER_YEAR))
                    for pay_dt, amt_pct in coupon_schedule
                    if pay_dt > curr_dt
                )
                bond_floor_pct = zcb_pv_pct + rem_coupons_pv_pct
                eff_vol = vols[worst_ticker] + basket_vol_bonus

                dip_val_norm = self.compute_down_and_in_put_pct(
                    spot_norm=worst_perf,
                    strike_norm=UNIT_STRIKE_NORM,
                    barrier_norm=barrier_ratio,
                    time_to_maturity=tau,
                    risk_free_rate=rf_today,
                    dividend_yield=divs[worst_ticker],
                    volatility=eff_vol,
                    already_knocked_in=knocked_in_so_far,
                )
                dip_val_pct = dip_val_norm * PERCENT_MULTIPLIER
                dirty_price_pct = max(ZERO_FLOAT, bond_floor_pct - dip_val_pct)

                accrued_pct = self._calculate_accrued_coupon_pct(
                    contract, coupon_schedule, curr_dt
                )
                clean_price_pct = max(ZERO_FLOAT, dirty_price_pct - accrued_pct)

                brc_greeks, dip_greeks = self.calculate_finite_difference_greeks(
                    spot_norm=worst_perf,
                    strike_norm=UNIT_STRIKE_NORM,
                    barrier_norm=barrier_ratio,
                    time_to_maturity=tau,
                    risk_free_rate=rf_today,
                    dividend_yield=divs[worst_ticker],
                    volatility=eff_vol,
                    already_knocked_in=knocked_in_so_far,
                )

            last_brc_greeks = brc_greeks
            last_dip_greeks = dip_greeks
            barrier_dist_pct = (worst_perf - barrier_ratio) * PERCENT_MULTIPLIER

            row_dict: Dict[str, object] = {
                "date": curr_dt,
                "worst_of_ticker": worst_ticker,
                "worst_of_perf_pct": round(worst_perf * PERCENT_MULTIPLIER, 2),
                "barrier_pct": round(barrier_ratio * PERCENT_MULTIPLIER, 2),
                "barrier_distance_pct": round(barrier_dist_pct, 2),
                "dirty_price_pct": round(dirty_price_pct, 2),
                "clean_price_pct": round(clean_price_pct, 2),
                "bond_floor_pct": round(bond_floor_pct, 2),
                "dip_value_pct": round(dip_val_pct, 2),
                "paid_coupons_pct": round(paid_coupons_pct, 2),
                "total_value_pct": round(dirty_price_pct + paid_coupons_pct, 2),
                "is_knocked_in": knocked_in_so_far,
                "is_called_early": called_early_so_far,
                "brc_delta": brc_greeks.delta,
                "brc_gamma": brc_greeks.gamma,
                "brc_vega": brc_greeks.vega,
                "brc_theta": brc_greeks.theta,
                "brc_vanna": brc_greeks.vanna,
                "dip_delta": dip_greeks.delta,
                "dip_gamma": dip_greeks.gamma,
                "dip_vega": dip_greeks.vega,
                "dip_theta": dip_greeks.theta,
                "dip_vanna": dip_greeks.vanna,
            }
            for tkr, p_val in perfs.items():
                row_dict[f"perf_{tkr}_pct"] = round(p_val * PERCENT_MULTIPLIER, 2)

            rows.append(row_dict)

        history_df = pd.DataFrame(rows)
        latest = history_df.iloc[-1]

        return LifecycleEvaluationResult(
            contract=contract,
            history_df=history_df,
            current_date=latest["date"],
            current_dirty_price_pct=float(latest["dirty_price_pct"]),
            current_clean_price_pct=float(latest["clean_price_pct"]),
            current_dip_value_pct=float(latest["dip_value_pct"]),
            current_bond_floor_pct=float(latest["bond_floor_pct"]),
            cumulative_coupons_paid_pct=float(latest["paid_coupons_pct"]),
            total_return_pct=round(
                float(latest["total_value_pct"]) - PAR_PERCENT, 2
            ),
            worst_of_ticker=str(latest["worst_of_ticker"]),
            worst_of_perf_pct=float(latest["worst_of_perf_pct"]),
            barrier_distance_pct=float(latest["barrier_distance_pct"]),
            is_knocked_in=bool(latest["is_knocked_in"]),
            knock_in_date=knock_in_dt,
            is_called_early=bool(latest["is_called_early"]),
            early_call_date=early_call_dt,
            brc_greeks=last_brc_greeks,
            dip_greeks=last_dip_greeks,
        )

    def build_spot_vol_stress_matrix(
        self,
        result: LifecycleEvaluationResult,
        spot_shocks_pct: Sequence[float] = DEFAULT_SPOT_SHOCKS_PCT,
        vol_shocks_pct: Sequence[float] = DEFAULT_VOL_SHOCKS_PCT,
    ) -> pd.DataFrame:
        """
        Builds a 2D scenario table of BRC prices and Deltas across spot and IV shocks.

        Why: Shows how quickly price and Delta change when the stock drops toward
        the barrier while volatility rises.
        """
        contract = result.contract
        curr_dt = result.current_date
        maturity_dt = contract.final_fixing_date
        tau = max(
            MIN_TIME_TO_MATURITY,
            (maturity_dt - curr_dt).days / CALENDAR_DAYS_PER_YEAR,
        )

        base_spot_norm = result.worst_of_perf_pct / PERCENT_MULTIPLIER
        barrier_norm = contract.underlyings[0].barrier_percent
        worst_u = next(
            (
                u
                for u in contract.underlyings
                if u.ticker == result.worst_of_ticker
            ),
            contract.underlyings[0],
        )
        base_vol = worst_u.annualized_volatility + (
            max(0, len(contract.underlyings) - 1) * WORST_OF_LIFECYCLE_VOL_BONUS
        )

        matrix_rows: List[Dict[str, object]] = []
        for s_shock in spot_shocks_pct:
            shocked_spot = max(
                MIN_STRESS_SPOT_NORM,
                base_spot_norm * (1.0 + s_shock / PERCENT_MULTIPLIER),
            )
            shocked_perf_pct = round(shocked_spot * PERCENT_MULTIPLIER, 1)
            row_data: Dict[str, object] = {
                "Spot Sokk / Worst-of Szint": (
                    f"{s_shock:+.0f}% ({shocked_perf_pct:.1f}%)"
                )
            }

            for v_shock in vol_shocks_pct:
                shocked_vol = max(
                    MIN_VOLATILITY_FLOOR,
                    base_vol + (v_shock / PERCENT_MULTIPLIER),
                )
                dip_pct = (
                    self.compute_down_and_in_put_pct(
                        spot_norm=shocked_spot,
                        strike_norm=UNIT_STRIKE_NORM,
                        barrier_norm=barrier_norm,
                        time_to_maturity=tau,
                        risk_free_rate=contract.risk_free_rate,
                        dividend_yield=worst_u.dividend_yield,
                        volatility=shocked_vol,
                        already_knocked_in=result.is_knocked_in,
                    )
                    * PERCENT_MULTIPLIER
                )
                mtm_pct = max(ZERO_FLOAT, result.current_bond_floor_pct - dip_pct)
                brc_g, _ = self.calculate_finite_difference_greeks(
                    spot_norm=shocked_spot,
                    strike_norm=UNIT_STRIKE_NORM,
                    barrier_norm=barrier_norm,
                    time_to_maturity=tau,
                    risk_free_rate=contract.risk_free_rate,
                    dividend_yield=worst_u.dividend_yield,
                    volatility=shocked_vol,
                    already_knocked_in=result.is_knocked_in,
                )
                col_label = f"IV {v_shock:+.0f}% (MtM | Δ)"
                row_data[col_label] = f"{mtm_pct:.2f}% | Δ {brc_g.delta:+.2f}"

            matrix_rows.append(row_data)

        return pd.DataFrame(matrix_rows)