"""
Module: src.pricing.brc_generator
Description: Generates and prices synthetic Barrier Reverse Convertible (BRC)
             contracts calibrated to market volatility and interest rates
             under the issuer zero-profit condition.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data.market_data import HistoricalAssetData
from src.data.product_models import BrcType, StructuredBrcTerms, UnderlyingAsset

# General product and Monte Carlo defaults
DEFAULT_NOMINAL_VALUE = 1000.0
DEFAULT_CURRENCY = "USD"
DEFAULT_BARRIER_PERCENT = 0.65
DEFAULT_TENOR_YEARS = 1.0
DEFAULT_ISSUER_MARGIN = 0.015
TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365
MONTE_CARLO_SIMULATION_COUNT = 50_000
MAX_SUPPORTED_UNDERLYINGS = 3
DEFAULT_RANDOM_SEED = 42

# Coupon frequency and general numeric constants
QUARTERLY_PERIODS_PER_YEAR = 4
SEMIANNUAL_PERIODS_PER_YEAR = 2
ANNUAL_PERIODS_PER_YEAR = 1
MIN_CORRELATION_HISTORY_DAYS = 20
PAR_REDEMPTION_RATIO = 1.0
ZERO_FLOOR = 0.0
MIN_ANNUITY_FLOOR = 1e-6
CHOLESKY_JITTER_EPSILON = 1e-7

# Early redemption thresholds by BRC product type
DEFAULT_AUTOCALL_BARRIER_PCT = 1.00
DEFAULT_TRIGGER_INITIAL_PCT = 1.00
DEFAULT_TRIGGER_STEP_DOWN_PCT = 0.03
TRIGGER_BARRIER_BUFFER = 0.05
DEFAULT_CALLABLE_SAFETY_PCT = 1.02
DEFAULT_CALLABLE_OPTION_SURCHARGE = 0.0060

# Multi-asset correlation and volatility adjustment constants
WORST_OF_CORRELATION_DISPERSION_FACTOR = 0.78
WORST_OF_MAX_IMPLIED_CORRELATION = 0.65
WORST_OF_BASKET_TAIL_VOL_MULTIPLIER = 1.03
DEFAULT_MEAN_BARRIER_RATIO = 0.50
MIN_CLAMPED_BARRIER_RATIO = 0.40
MAX_CLAMPED_BARRIER_RATIO = 0.85
BARRIER_ADJ_BASE_RATIO = 0.50
BARRIER_ADJ_PEAK_RATIO = 0.58
BARRIER_ADJ_TAPER_END_RATIO = 0.75
BARRIER_ADJ_SLOPE = 0.64
HIGH_VOL_BASKET_MEMBER_THRESHOLD = 0.38
MULTI_YEAR_VARIANCE_DAMPING_EXP = -0.22

# Continuity correction constant for daily vs. continuous barrier checks (BGK, 1997)
BROADIE_GLASSERMAN_KOU_BETA = 0.5826

# Synthetic ISIN formatting constants
ISIN_COUNTRY_PREFIX = "CH"
ISIN_TICKER_PREFIX_LEN = 4
ARCHETYPE_ISIN_CODES: Dict[BrcType, str] = {
    BrcType.STANDARD: "S",
    BrcType.AUTOCALLABLE: "A",
    BrcType.CALLABLE: "C",
    BrcType.TRIGGER: "T",
}


@dataclass(frozen=True)
class ArchetypeValuationMetrics:
    """
    Stores Monte Carlo present value metrics used to solve the fair BRC coupon.

    Why: Keeps the simulation outputs separate from the coupon solver so all
    four BRC types can share the same valuation pipeline.
    """

    surviving_dip_pv_pct: float
    expected_principal_pv_pct: float
    effective_annuity_factor: float
    early_redemption_prob: float
    expected_duration_years: float


class BrcProductGenerator:
    """
    Creates and prices synthetic BRC contracts from historical market data.

    Why: Calibrates fair coupon rates automatically to each issuance date's
    volatility, correlation, and interest rate environment.
    """

    def __init__(
        self,
        nominal_value: float = DEFAULT_NOMINAL_VALUE,
        issuer_margin: float = DEFAULT_ISSUER_MARGIN,
        simulation_count: int = MONTE_CARLO_SIMULATION_COUNT,
        random_seed: Optional[int] = DEFAULT_RANDOM_SEED,
    ) -> None:
        if nominal_value <= ZERO_FLOOR or simulation_count <= 0:
            raise ValueError(
                "Nominal value and simulation count must be strictly positive."
            )

        self._nominal_value = nominal_value
        self._issuer_margin = issuer_margin
        self._simulation_count = simulation_count
        self._random_seed = random_seed

    @staticmethod
    def _resolve_periods_per_year(frequency: str) -> int:
        """Converts a coupon frequency string to number of payments per year."""
        freq_clean = frequency.lower().strip()
        if freq_clean == "quarterly":
            return QUARTERLY_PERIODS_PER_YEAR
        if freq_clean in ("semiannually", "semi-annually"):
            return SEMIANNUAL_PERIODS_PER_YEAR
        return ANNUAL_PERIODS_PER_YEAR

    def _calculate_annuity_factor(
        self,
        risk_free_rate: float,
        tenor_years: float,
        frequency: str,
    ) -> float:
        """
        Computes the discounted annuity factor for scheduled coupon payments.

        Why: Discounts each periodic coupon payment back to the issuance date.
        """
        periods_per_year = self._resolve_periods_per_year(frequency)
        total_payments = max(1, int(round(tenor_years * periods_per_year)))
        payment_times = np.linspace(
            PAR_REDEMPTION_RATIO / periods_per_year,
            tenor_years,
            total_payments,
        )
        discount_factors = np.exp(-risk_free_rate * payment_times)
        return float(np.sum(discount_factors) / periods_per_year)

    @staticmethod
    def _resolve_pricing_volatility(
        market_snapshot: pd.Series,
        use_implied_volatility: bool,
        explicit_volatility: Optional[float],
    ) -> float:
        """
        Selects the volatility input for pricing (manual override, implied proxy, or realized).

        Why: Lets the caller pass ThetaData implied volatility directly or fall
        back to historical volatility when live option data is unavailable.
        """
        if explicit_volatility is not None:
            return float(explicit_volatility)

        if use_implied_volatility and "proxy_implied_volatility" in market_snapshot.index:
            return float(market_snapshot["proxy_implied_volatility"])

        return float(market_snapshot["rolling_volatility"])

    def _estimate_correlation_matrix(
        self,
        assets_data: Sequence[HistoricalAssetData],
        target_timestamp: pd.Timestamp | date | str,
        lookback_days: int = TRADING_DAYS_PER_YEAR,
    ) -> np.ndarray:
        """
        Estimates the historical return correlation matrix prior to issuance.

        Why: Multi-asset Monte Carlo paths need realistic correlations between
        stocks without using any future price data.
        """
        cutoff_ts = pd.Timestamp(target_timestamp)
        return_dict = {}

        for asset in assets_data:
            df = asset.prices
            eligible_df = df.loc[df.index <= cutoff_ts].tail(lookback_days)
            return_dict[asset.ticker] = eligible_df["Close"].pct_change().dropna()

        combined_returns = pd.DataFrame(return_dict).dropna()
        if combined_returns.empty or len(combined_returns) < MIN_CORRELATION_HISTORY_DAYS:
            return np.eye(len(assets_data))

        correlation_matrix = combined_returns.corr().to_numpy().copy()
        np.fill_diagonal(
            correlation_matrix,
            np.diag(correlation_matrix) + CHOLESKY_JITTER_EPSILON,
        )
        return correlation_matrix

    @staticmethod
    def _compute_barrier_tail_vol_multiplier(clamped_barrier: float) -> float:
        """
        Returns a small extra volatility multiplier for multi-asset deep barriers.

        Why: Deep barriers (50%-58%) carry more downside skew risk in worst-of
        baskets, while higher barriers (>=75%) behave closer to standard puts.
        """
        peak_add_on = BARRIER_ADJ_SLOPE * (
            BARRIER_ADJ_PEAK_RATIO - BARRIER_ADJ_BASE_RATIO
        )
        peak_mult = WORST_OF_BASKET_TAIL_VOL_MULTIPLIER + peak_add_on

        if clamped_barrier <= BARRIER_ADJ_BASE_RATIO:
            return WORST_OF_BASKET_TAIL_VOL_MULTIPLIER

        if clamped_barrier <= BARRIER_ADJ_PEAK_RATIO:
            add_on = BARRIER_ADJ_SLOPE * (clamped_barrier - BARRIER_ADJ_BASE_RATIO)
            return WORST_OF_BASKET_TAIL_VOL_MULTIPLIER + add_on

        if clamped_barrier >= BARRIER_ADJ_TAPER_END_RATIO:
            return PAR_REDEMPTION_RATIO

        taper_frac = (clamped_barrier - BARRIER_ADJ_PEAK_RATIO) / (
            BARRIER_ADJ_TAPER_END_RATIO - BARRIER_ADJ_PEAK_RATIO
        )
        return float(peak_mult - taper_frac * (peak_mult - PAR_REDEMPTION_RATIO))

    @staticmethod
    def _apply_worst_of_correlation_dispersion(
        correlation_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Moderately discounts historical correlations for worst-of basket pricing.

        Why: In option markets, implied correlations for worst-of products are
        typically lower than historical correlations; this reflects that risk
        while keeping the matrix valid for Cholesky decomposition.
        """
        num_assets = correlation_matrix.shape[0]
        if num_assets <= 1:
            return correlation_matrix

        dispersed = correlation_matrix.copy().astype(float)
        for i in range(num_assets):
            for j in range(num_assets):
                if i != j:
                    scaled_corr = (
                        dispersed[i, j] * WORST_OF_CORRELATION_DISPERSION_FACTOR
                    )
                    dispersed[i, j] = min(
                        WORST_OF_MAX_IMPLIED_CORRELATION, scaled_corr
                    )
        np.fill_diagonal(
            dispersed,
            np.ones(num_assets) + CHOLESKY_JITTER_EPSILON,
        )

        # Fall back to uniform scaling if capping breaks positive definiteness
        try:
            np.linalg.cholesky(dispersed)
            return dispersed
        except np.linalg.LinAlgError:
            uniform_shrunk = (
                correlation_matrix * WORST_OF_CORRELATION_DISPERSION_FACTOR
            )
            np.fill_diagonal(
                uniform_shrunk,
                np.ones(num_assets) + CHOLESKY_JITTER_EPSILON,
            )
            return uniform_shrunk

    def _simulate_normalized_paths(
        self,
        num_assets: int,
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        tenor_years: float,
        mean_barrier_ratio: float = DEFAULT_MEAN_BARRIER_RATIO,
    ) -> np.ndarray:
        """
        Simulates correlated normalized stock price paths (S_t / S_0) via GBM.

        Why: Generates daily trajectories for all basket stocks so barrier hits
        and early redemption checks can be evaluated across all paths at once.
        """
        rng = np.random.default_rng(self._random_seed)
        time_steps = max(1, int(round(tenor_years * TRADING_DAYS_PER_YEAR)))
        delta_t = tenor_years / float(time_steps)
        sqrt_delta_t = np.sqrt(delta_t)

        effective_corr = self._apply_worst_of_correlation_dispersion(
            correlation_matrix
        )
        cholesky_lower = np.linalg.cholesky(effective_corr)
        independent_normals = rng.standard_normal(
            (self._simulation_count, time_steps, num_assets)
        )
        correlated_shocks = np.matmul(independent_normals, cholesky_lower.T)

        normalized_paths = np.ones(
            (self._simulation_count, time_steps + 1, num_assets), dtype=float
        )

        clamped_barrier = float(
            np.clip(
                mean_barrier_ratio,
                MIN_CLAMPED_BARRIER_RATIO,
                MAX_CLAMPED_BARRIER_RATIO,
            )
        )
        if num_assets > 1:
            base_tail_mult = self._compute_barrier_tail_vol_multiplier(
                clamped_barrier
            )
            multi_year_damping = float(
                max(PAR_REDEMPTION_RATIO, float(tenor_years))
                ** MULTI_YEAR_VARIANCE_DAMPING_EXP
            )
        else:
            base_tail_mult = PAR_REDEMPTION_RATIO
            multi_year_damping = PAR_REDEMPTION_RATIO

        for i in range(num_assets):
            raw_vol_i = float(volatilities[i])
            if num_assets > 1 and raw_vol_i > HIGH_VOL_BASKET_MEMBER_THRESHOLD:
                eff_vol_i = raw_vol_i * multi_year_damping
            else:
                eff_vol_i = raw_vol_i * base_tail_mult * multi_year_damping

            drift_i = (
                risk_free_rate - dividend_yields[i] - 0.5 * (eff_vol_i ** 2)
            ) * delta_t
            diffusion_i = eff_vol_i * sqrt_delta_t
            log_increments = drift_i + diffusion_i * correlated_shocks[:, :, i]
            normalized_paths[:, 1:, i] = np.exp(np.cumsum(log_increments, axis=1))

        return normalized_paths

    @staticmethod
    def _determine_stopping_periods(
        normalized_paths: np.ndarray,
        barrier_thresholds: np.ndarray,
        observation_steps: np.ndarray,
        product_type: BrcType,
        autocall_barrier_pct: float,
        trigger_step_down_pct: float,
    ) -> np.ndarray:
        """
        Finds the observation period index where each simulated path terminates.

        Why: Applies each BRC type's early redemption rule (Autocallable at 100%,
        Trigger step-down, Issuer Callable when safely above par, or Standard held
        to final maturity).
        """
        num_sims = normalized_paths.shape[0]
        num_obs = len(observation_steps)
        final_obs_idx = num_obs - 1
        stopping_indices = np.full(num_sims, final_obs_idx, dtype=int)

        if product_type == BrcType.STANDARD or num_obs <= 1:
            return stopping_indices

        still_alive = np.ones(num_sims, dtype=bool)

        for obs_idx in range(final_obs_idx):
            step_col = int(observation_steps[obs_idx])
            current_spots_norm = normalized_paths[:, step_col, :]
            worst_of_current = np.min(current_spots_norm, axis=1)

            if product_type == BrcType.AUTOCALLABLE:
                redeem_mask = worst_of_current >= autocall_barrier_pct
            elif product_type == BrcType.TRIGGER:
                step_threshold = max(
                    float(np.max(barrier_thresholds)) + TRIGGER_BARRIER_BUFFER,
                    DEFAULT_TRIGGER_INITIAL_PCT - obs_idx * trigger_step_down_pct,
                )
                redeem_mask = worst_of_current >= step_threshold
            elif product_type == BrcType.CALLABLE:
                path_min_so_far = np.min(
                    normalized_paths[:, : step_col + 1, :], axis=1
                )
                no_breach_so_far = np.all(
                    path_min_so_far > barrier_thresholds, axis=1
                )
                redeem_mask = (
                    (worst_of_current >= DEFAULT_CALLABLE_SAFETY_PCT)
                    & no_breach_so_far
                )
            else:
                redeem_mask = np.zeros(num_sims, dtype=bool)

            triggered_now = still_alive & redeem_mask
            stopping_indices[triggered_now] = obs_idx
            still_alive[triggered_now] = False

        return stopping_indices

    def _evaluate_archetype_metrics(
        self,
        spot_prices: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        tenor_years: float,
        coupon_frequency: str,
        product_type: BrcType = BrcType.STANDARD,
        is_american: bool = True,
        autocall_barrier_pct: float = DEFAULT_AUTOCALL_BARRIER_PCT,
        trigger_step_down_pct: float = DEFAULT_TRIGGER_STEP_DOWN_PCT,
    ) -> ArchetypeValuationMetrics:
        """
        Runs the Monte Carlo simulation and computes expected option and bond PVs.

        Why: Produces the exact discounted cash-flow components needed to solve
        the fair coupon rate for any supported BRC type.
        """
        num_assets = len(spot_prices)
        barrier_thresholds = np.asarray(barrier_levels, dtype=float) / np.asarray(
            spot_prices, dtype=float
        )
        normalized_paths = self._simulate_normalized_paths(
            num_assets=num_assets,
            risk_free_rate=risk_free_rate,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
            correlation_matrix=correlation_matrix,
            tenor_years=tenor_years,
            mean_barrier_ratio=float(np.mean(barrier_thresholds)),
        )

        time_steps = normalized_paths.shape[1] - 1
        periods_per_year = self._resolve_periods_per_year(coupon_frequency)
        total_obs = max(1, int(round(tenor_years * periods_per_year)))

        obs_times = np.linspace(
            PAR_REDEMPTION_RATIO / periods_per_year, tenor_years, total_obs
        )
        obs_steps = np.round((obs_times / tenor_years) * time_steps).astype(int)
        obs_steps[-1] = time_steps

        stopping_idx = self._determine_stopping_periods(
            normalized_paths=normalized_paths,
            barrier_thresholds=barrier_thresholds,
            observation_steps=obs_steps,
            product_type=product_type,
            autocall_barrier_pct=autocall_barrier_pct,
            trigger_step_down_pct=trigger_step_down_pct,
        )

        # Check barrier knock-in on paths that survive to maturity.
        # Multi-asset baskets apply the Broadie-Glasserman-Kou continuity adjustment.
        survived_to_maturity = stopping_idx == (total_obs - 1)
        if is_american:
            asset_min_perf = np.min(normalized_paths, axis=1)
            if num_assets > 1:
                delta_t = tenor_years / float(max(1, time_steps))
                vol_array = np.asarray(volatilities, dtype=float)
                continuous_thresholds = barrier_thresholds * np.exp(
                    BROADIE_GLASSERMAN_KOU_BETA * vol_array * np.sqrt(delta_t)
                )
                knocked_in = np.any(
                    asset_min_perf <= continuous_thresholds, axis=1
                )
            else:
                knocked_in = np.any(asset_min_perf <= barrier_thresholds, axis=1)
        else:
            asset_term_perf = normalized_paths[:, -1, :]
            knocked_in = np.any(asset_term_perf <= barrier_thresholds, axis=1)

        terminal_worst_of = np.min(normalized_paths[:, -1, :], axis=1)
        put_payoff_pct = np.maximum(
            PAR_REDEMPTION_RATIO - terminal_worst_of, ZERO_FLOOR
        )

        # Only paths that are not called early can incur a maturity DIP loss
        active_dip_payoffs = np.where(
            survived_to_maturity & knocked_in, put_payoff_pct, ZERO_FLOOR
        )
        maturity_df = float(np.exp(-risk_free_rate * tenor_years))
        surviving_dip_pv = maturity_df * float(np.mean(active_dip_payoffs))

        path_stop_times = obs_times[stopping_idx]
        principal_pv_pct = float(
            np.mean(np.exp(-risk_free_rate * path_stop_times))
        )

        period_discounts = np.exp(-risk_free_rate * obs_times) / float(
            periods_per_year
        )
        cumulative_annuities = np.cumsum(period_discounts)
        effective_annuity = float(np.mean(cumulative_annuities[stopping_idx]))

        early_redemption_prob = float(np.mean(~survived_to_maturity))
        expected_duration = float(np.mean(path_stop_times))

        return ArchetypeValuationMetrics(
            surviving_dip_pv_pct=surviving_dip_pv,
            expected_principal_pv_pct=principal_pv_pct,
            effective_annuity_factor=effective_annuity,
            early_redemption_prob=early_redemption_prob,
            expected_duration_years=expected_duration,
        )

    def _simulate_worst_of_down_and_in_put(
        self,
        spot_prices: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        tenor_years: float,
        is_american: bool = True,
    ) -> float:
        """Prices a Standard multi-asset worst-of Down-and-In Put as a fraction of par."""
        metrics = self._evaluate_archetype_metrics(
            spot_prices=spot_prices,
            barrier_levels=barrier_levels,
            risk_free_rate=risk_free_rate,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
            correlation_matrix=correlation_matrix,
            tenor_years=tenor_years,
            coupon_frequency="quarterly",
            product_type=BrcType.STANDARD,
            is_american=is_american,
        )
        return metrics.surviving_dip_pv_pct

    def _simulate_down_and_in_put(
        self,
        spot_price: float,
        strike_price: float,
        barrier_level: float,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
        tenor_years: float,
        is_american: bool = True,
    ) -> float:
        """Prices a single-stock Down-and-In Put as a fraction of par."""
        _ = strike_price
        return self._simulate_worst_of_down_and_in_put(
            spot_prices=[spot_price],
            barrier_levels=[barrier_level],
            risk_free_rate=risk_free_rate,
            dividend_yields=[dividend_yield],
            volatilities=[volatility],
            correlation_matrix=np.array([[PAR_REDEMPTION_RATIO]]),
            tenor_years=tenor_years,
            is_american=is_american,
        )

    def solve_fair_coupon_rate(
        self,
        risk_free_rate: float,
        tenor_years: float,
        down_and_in_put_pct: float,
        frequency: str = "quarterly",
    ) -> float:
        """
        Solves for the fair annual coupon of a fixed-maturity Standard BRC.

        Why: Sets the initial product value equal to 100% minus the issuer margin.
        """
        annuity_factor = self._calculate_annuity_factor(
            risk_free_rate, tenor_years, frequency
        )
        discount_to_maturity = float(np.exp(-risk_free_rate * tenor_years))

        # 1 - margin = exp(-r * T) + coupon * annuity - DIP
        numerator = (
            (PAR_REDEMPTION_RATIO - self._issuer_margin)
            - discount_to_maturity
            + down_and_in_put_pct
        )
        return max(ZERO_FLOOR, float(numerator / annuity_factor))

    def solve_archetype_coupon_rate(
        self,
        metrics: ArchetypeValuationMetrics,
        product_type: BrcType,
        risk_free_rate: float,
        tenor_years: float,
        frequency: str = "quarterly",
    ) -> float:
        """
        Solves the fair annual coupon rate for any supported BRC product type.

        Why: Callable notes add a small call-option surcharge over the full
        annuity, while Autocallable and Trigger notes adjust funding costs for
        their shorter expected life.
        """
        full_annuity = self._calculate_annuity_factor(
            risk_free_rate=risk_free_rate,
            tenor_years=tenor_years,
            frequency=frequency,
        )

        if product_type == BrcType.CALLABLE:
            discount_to_maturity = float(np.exp(-risk_free_rate * tenor_years))
            numerator = (
                (PAR_REDEMPTION_RATIO - self._issuer_margin)
                - discount_to_maturity
                + metrics.surviving_dip_pv_pct
                + (DEFAULT_CALLABLE_OPTION_SURCHARGE * tenor_years)
            )
            return max(
                ZERO_FLOOR, float(numerator / max(MIN_ANNUITY_FLOOR, full_annuity))
            )

        duration_ratio = metrics.effective_annuity_factor / max(
            MIN_ANNUITY_FLOOR, full_annuity
        )
        effective_margin = self._issuer_margin * duration_ratio

        base_funding_spread = (
            (PAR_REDEMPTION_RATIO - effective_margin)
            - metrics.expected_principal_pv_pct
        ) / max(MIN_ANNUITY_FLOOR, metrics.effective_annuity_factor)

        dip_option_spread = metrics.surviving_dip_pv_pct / max(
            MIN_ANNUITY_FLOOR, full_annuity
        )
        return max(ZERO_FLOOR, float(base_funding_spread + dip_option_spread))

    def _extract_issuance_inputs(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float,
        use_implied_volatility: bool,
        explicit_volatilities: Optional[Sequence[float]],
    ) -> Tuple[
        List[float],
        List[float],
        List[float],
        List[float],
        List[float],
        List[UnderlyingAsset],
    ]:
        """Collects spot prices, barriers, volatilities, and rates on issuance_date."""
        target_timestamp = pd.Timestamp(issuance_date)
        spot_prices: List[float] = []
        barrier_levels: List[float] = []
        dividend_yields: List[float] = []
        pricing_volatilities: List[float] = []
        risk_free_rates: List[float] = []
        underlying_models: List[UnderlyingAsset] = []

        for idx, asset in enumerate(assets_data):
            df = asset.prices
            eligible_dates = df.index[df.index >= target_timestamp]
            if eligible_dates.empty:
                raise ValueError(
                    f"No pricing data for {asset.ticker} on or after {issuance_date}"
                )
            market_snapshot = df.loc[eligible_dates[0]]

            spot = float(market_snapshot["Close"])
            barrier = round(spot * barrier_percent, 2)
            rf_rate = float(market_snapshot["risk_free_rate"])

            explicit_vol = (
                explicit_volatilities[idx] if explicit_volatilities else None
            )
            vol = self._resolve_pricing_volatility(
                market_snapshot=market_snapshot,
                use_implied_volatility=use_implied_volatility,
                explicit_volatility=explicit_vol,
            )

            spot_prices.append(spot)
            barrier_levels.append(barrier)
            dividend_yields.append(asset.dividend_yield)
            pricing_volatilities.append(vol)
            risk_free_rates.append(rf_rate)

            underlying_models.append(
                UnderlyingAsset(
                    ticker=asset.ticker,
                    reference_level=round(spot, 2),
                    strike_price=round(spot, 2),
                    barrier_level=barrier,
                    barrier_percent=barrier_percent,
                    annualized_volatility=round(vol, 4),
                    dividend_yield=asset.dividend_yield,
                    company_name=asset.ticker,
                )
            )

        return (
            spot_prices,
            barrier_levels,
            dividend_yields,
            pricing_volatilities,
            risk_free_rates,
            underlying_models,
        )

    @staticmethod
    def _build_synthetic_isin(
        assets_data: Sequence[HistoricalAssetData],
        initial_date: date,
        product_type: BrcType,
    ) -> str:
        """Constructs a readable synthetic ISIN code from tickers, date, and type."""
        ticker_prefix = "".join(
            a.ticker[:ISIN_TICKER_PREFIX_LEN].upper() for a in assets_data
        )
        type_code = ARCHETYPE_ISIN_CODES.get(product_type, "0")
        return f"{ISIN_COUNTRY_PREFIX}{ticker_prefix}{initial_date.strftime('%y%m%d')}{type_code}"

    def generate_worst_of_brc(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
        explicit_volatilities: Optional[Sequence[float]] = None,
        custom_correlation_matrix: Optional[np.ndarray] = None,
        product_type: BrcType = BrcType.STANDARD,
        autocall_barrier_pct: float = DEFAULT_AUTOCALL_BARRIER_PCT,
        trigger_step_down_pct: float = DEFAULT_TRIGGER_STEP_DOWN_PCT,
    ) -> StructuredBrcTerms:
        """
        Builds and prices a single-stock or multi-asset worst-of BRC (1 to 3 stocks).

        Why: Main entry point for calibrating a BRC contract to market conditions
        on any chosen historical issuance date.
        """
        num_assets = len(assets_data)
        if not (1 <= num_assets <= MAX_SUPPORTED_UNDERLYINGS):
            raise ValueError(
                f"Supported number of underlyings is between 1 and "
                f"{MAX_SUPPORTED_UNDERLYINGS}. Received: {num_assets}"
            )

        target_timestamp = pd.Timestamp(issuance_date)
        (
            spot_prices,
            barrier_levels,
            dividend_yields,
            pricing_volatilities,
            risk_free_rates,
            underlying_models,
        ) = self._extract_issuance_inputs(
            assets_data=assets_data,
            issuance_date=issuance_date,
            barrier_percent=barrier_percent,
            use_implied_volatility=use_implied_volatility,
            explicit_volatilities=explicit_volatilities,
        )

        benchmark_rf = float(np.mean(risk_free_rates))

        if custom_correlation_matrix is not None:
            correlation_matrix = custom_correlation_matrix
        elif num_assets == 1:
            correlation_matrix = np.array([[PAR_REDEMPTION_RATIO]])
        else:
            correlation_matrix = self._estimate_correlation_matrix(
                assets_data, target_timestamp
            )

        metrics = self._evaluate_archetype_metrics(
            spot_prices=spot_prices,
            barrier_levels=barrier_levels,
            risk_free_rate=benchmark_rf,
            dividend_yields=dividend_yields,
            volatilities=pricing_volatilities,
            correlation_matrix=correlation_matrix,
            tenor_years=tenor_years,
            coupon_frequency=coupon_frequency,
            product_type=product_type,
            is_american=True,
            autocall_barrier_pct=autocall_barrier_pct,
            trigger_step_down_pct=trigger_step_down_pct,
        )

        fair_coupon = self.solve_archetype_coupon_rate(
            metrics=metrics,
            product_type=product_type,
            risk_free_rate=benchmark_rf,
            tenor_years=tenor_years,
            frequency=coupon_frequency,
        )

        initial_date = target_timestamp.date()
        final_date = initial_date + timedelta(
            days=int(tenor_years * CALENDAR_DAYS_PER_YEAR)
        )
        synthetic_isin = self._build_synthetic_isin(
            assets_data=assets_data,
            initial_date=initial_date,
            product_type=product_type,
        )

        return StructuredBrcTerms(
            isin=synthetic_isin,
            product_type=product_type,
            currency=DEFAULT_CURRENCY,
            nominal_value=self._nominal_value,
            coupon_rate=round(fair_coupon, 4),
            coupon_frequency=coupon_frequency,
            initial_fixing_date=initial_date,
            final_fixing_date=final_date,
            tenor_years=tenor_years,
            risk_free_rate=round(benchmark_rf, 4),
            issuer_margin=self._issuer_margin,
            underlyings=underlying_models,
            is_american_barrier=True,
        )

    def generate_standard_brc(
        self,
        asset_data: HistoricalAssetData,
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
        explicit_volatility: Optional[float] = None,
        product_type: BrcType = BrcType.STANDARD,
    ) -> StructuredBrcTerms:
        """Convenience wrapper to generate a single-stock BRC contract."""
        return self.generate_worst_of_brc(
            assets_data=[asset_data],
            issuance_date=issuance_date,
            barrier_percent=barrier_percent,
            tenor_years=tenor_years,
            coupon_frequency=coupon_frequency,
            use_implied_volatility=use_implied_volatility,
            explicit_volatilities=(
                [explicit_volatility] if explicit_volatility is not None else None
            ),
            product_type=product_type,
        )

    def generate_autocallable_brc(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        autocall_barrier_pct: float = DEFAULT_AUTOCALL_BARRIER_PCT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
    ) -> StructuredBrcTerms:
        """Generates an Autocallable BRC that redeems early at the autocall level."""
        return self.generate_worst_of_brc(
            assets_data=assets_data,
            issuance_date=issuance_date,
            barrier_percent=barrier_percent,
            tenor_years=tenor_years,
            coupon_frequency=coupon_frequency,
            use_implied_volatility=use_implied_volatility,
            product_type=BrcType.AUTOCALLABLE,
            autocall_barrier_pct=autocall_barrier_pct,
        )

    def generate_callable_brc(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
    ) -> StructuredBrcTerms:
        """Generates an Issuer Callable BRC with early call right at par."""
        return self.generate_worst_of_brc(
            assets_data=assets_data,
            issuance_date=issuance_date,
            barrier_percent=barrier_percent,
            tenor_years=tenor_years,
            coupon_frequency=coupon_frequency,
            use_implied_volatility=use_implied_volatility,
            product_type=BrcType.CALLABLE,
        )

    def generate_trigger_brc(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        trigger_step_down_pct: float = DEFAULT_TRIGGER_STEP_DOWN_PCT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
    ) -> StructuredBrcTerms:
        """Generates a Step-Down Trigger BRC with decreasing early redemption levels."""
        return self.generate_worst_of_brc(
            assets_data=assets_data,
            issuance_date=issuance_date,
            barrier_percent=barrier_percent,
            tenor_years=tenor_years,
            coupon_frequency=coupon_frequency,
            use_implied_volatility=use_implied_volatility,
            product_type=BrcType.TRIGGER,
            trigger_step_down_pct=trigger_step_down_pct,
        )

    def generate_all_archetypes(
        self,
        assets_data: Sequence[HistoricalAssetData],
        issuance_date: str,
        barrier_percent: float = DEFAULT_BARRIER_PERCENT,
        tenor_years: float = DEFAULT_TENOR_YEARS,
        coupon_frequency: str = "quarterly",
        use_implied_volatility: bool = True,
    ) -> Dict[BrcType, StructuredBrcTerms]:
        """
        Generates all four BRC types side-by-side on the same market data.

        Why: Makes it easy to compare fair coupon rates across product variants.
        """
        return {
            brc_type: self.generate_worst_of_brc(
                assets_data=assets_data,
                issuance_date=issuance_date,
                barrier_percent=barrier_percent,
                tenor_years=tenor_years,
                coupon_frequency=coupon_frequency,
                use_implied_volatility=use_implied_volatility,
                product_type=brc_type,
            )
            for brc_type in BrcType
        }