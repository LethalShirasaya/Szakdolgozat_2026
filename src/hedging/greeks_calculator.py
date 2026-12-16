"""
Module: src.hedging.greeks_calculator
Description: Calculates option sensitivities (Delta, Gamma, Cross-Gamma, Vega,
             and Vanna) for single-stock and multi-asset worst-of BRCs using
             finite differences with Common Random Numbers (CRN).
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from src.pricing.brc_generator import BrcProductGenerator, TRADING_DAYS_PER_YEAR

# Finite-difference bump sizes and CRN simulation constants
DEFAULT_PRICE_BUMP_RATIO = 0.025  # 2.5% relative spot shift for Delta and Gamma
DEFAULT_VOL_BUMP_ABSOLUTE = 0.01  # +1% (0.01) absolute volatility shift
MIN_VOLATILITY_FLOOR = 0.01
DEFAULT_CRN_SEED = 42
MAX_CRN_TENOR_YEARS = 2

PAR_REDEMPTION_FACTOR = 1.0
ZERO_FLOAT = 0.0
CENTRAL_DIFF_DIVISOR = 2.0
CROSS_GAMMA_DIVISOR = 4.0
PAYMENT_TIME_EPSILON = 1e-6

QUARTERLY_PERIODS_PER_YEAR = 4
SEMIANNUAL_PERIODS_PER_YEAR = 2
ANNUAL_PERIODS_PER_YEAR = 1


@dataclass(frozen=True)
class BasketGreeksSnapshot:
    """
    Stores secondary-market BRC values and option Greeks for one trading day.

    Why: Passes option values and sensitivities cleanly between the pricing
    engine, the sentiment adjustment layer, and the portfolio hedger.
    """

    dip_value_pct: float
    brc_value_pct: float
    deltas: List[float]
    gammas: List[float]
    cross_gamma_matrix: np.ndarray
    vegas: List[float]
    vannas: List[float]


class GreeksCalculator:
    """
    Computes Monte Carlo finite-difference Greeks for single- and multi-asset BRCs.

    Why: Multi-asset American worst-of barrier options have no closed-form Greeks.
    Using central differences with Common Random Numbers (CRN) keeps daily hedge
    ratios smooth and avoids Monte Carlo noise.
    """

    def __init__(
        self,
        pricing_engine: BrcProductGenerator,
        price_bump_ratio: float = DEFAULT_PRICE_BUMP_RATIO,
        vol_bump_absolute: float = DEFAULT_VOL_BUMP_ABSOLUTE,
        random_seed: int = DEFAULT_CRN_SEED,
    ) -> None:
        if price_bump_ratio <= ZERO_FLOAT or vol_bump_absolute <= ZERO_FLOAT:
            raise ValueError("Perturbation bump sizes must be strictly positive.")
        self._engine = pricing_engine
        self._price_bump_ratio = price_bump_ratio
        self._vol_bump_absolute = vol_bump_absolute
        self._random_seed = random_seed

    @staticmethod
    def _validate_inputs(
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        remaining_tenor_years: float,
    ) -> None:
        """
        Checks array lengths, matrix dimensions, and positive price bounds.

        Why: Catches mismatched basket inputs early before running simulations.
        """
        num_assets = len(spot_prices)
        if num_assets == 0:
            raise ValueError("At least one underlying asset must be provided.")

        lengths = (
            len(initial_spots),
            len(barrier_levels),
            len(dividend_yields),
            len(volatilities),
        )
        if any(length != num_assets for length in lengths):
            raise ValueError(
                "All asset parameter sequences must have identical length."
            )

        if correlation_matrix.shape != (num_assets, num_assets):
            raise ValueError(
                f"Correlation matrix shape {correlation_matrix.shape} does not "
                f"match asset count ({num_assets}, {num_assets})."
            )

        if any(s <= ZERO_FLOAT for s in spot_prices) or any(
            s0 <= ZERO_FLOAT for s0 in initial_spots
        ):
            raise ValueError(
                "Spot and initial reference prices must be strictly positive."
            )

        if remaining_tenor_years < ZERO_FLOAT:
            raise ValueError("Remaining tenor cannot be negative.")

    def _generate_correlated_shocks(
        self,
        num_assets: int,
        time_steps: int,
        correlation_matrix: np.ndarray,
    ) -> np.ndarray:
        """
        Generates correlated random shocks using antithetic variates on a fixed grid.

        Why: Pairing +Z with -Z lowers simulation variance near the barrier, while
        slicing a fixed-size random grid keeps paths aligned as maturity shortens.
        """
        rng = np.random.default_rng(self._random_seed)
        try:
            cholesky_lower = np.linalg.cholesky(correlation_matrix)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Correlation matrix is not positive-definite.") from exc

        max_grid_steps = max(
            time_steps, int(MAX_CRN_TENOR_YEARS * TRADING_DAYS_PER_YEAR)
        )
        total_sims = self._engine._simulation_count
        half_sims = max(1, total_sims // 2)

        half_normals = rng.standard_normal(
            (half_sims, max_grid_steps, num_assets)
        )
        antithetic_normals = np.concatenate(
            [half_normals, -half_normals], axis=0
        )
        if antithetic_normals.shape[0] < total_sims:
            extra = rng.standard_normal((1, max_grid_steps, num_assets))
            antithetic_normals = np.concatenate(
                [antithetic_normals, extra], axis=0
            )

        sliced_normals = antithetic_normals[:, :time_steps, :]
        return np.matmul(sliced_normals, cholesky_lower.T)

    @staticmethod
    def _simulate_unit_path_statistics(
        correlated_shocks: np.ndarray,
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        remaining_tenor_years: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes minimum and terminal path multipliers starting from 1.0.

        Why: Since GBM paths scale linearly with current spot, reusing unit
        minima and terminal values makes spot bumps very fast.
        """
        num_sims, time_steps, num_assets = correlated_shocks.shape
        delta_t = remaining_tenor_years / float(time_steps)
        sqrt_delta_t = np.sqrt(delta_t)

        unit_minima = np.ones((num_sims, num_assets))
        unit_terminals = np.ones((num_sims, num_assets))

        for i in range(num_assets):
            drift_i = (
                risk_free_rate - dividend_yields[i] - 0.5 * (volatilities[i] ** 2)
            ) * delta_t
            diffusion_i = volatilities[i] * sqrt_delta_t
            log_increments = drift_i + diffusion_i * correlated_shocks[:, :, i]

            cumulative_returns = np.exp(np.cumsum(log_increments, axis=1))
            path_min = np.minimum(
                PAR_REDEMPTION_FACTOR, np.min(cumulative_returns, axis=1)
            )

            unit_minima[:, i] = path_min
            unit_terminals[:, i] = cumulative_returns[:, -1]

        return unit_minima, unit_terminals

    @staticmethod
    def _evaluate_dip_from_statistics(
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        unit_minima: np.ndarray,
        unit_terminals: np.ndarray,
        risk_free_rate: float,
        remaining_tenor_years: float,
        barrier_already_breached: bool = False,
        is_american: bool = True,
    ) -> float:
        """
        Prices the worst-of Down-and-In Put (fraction of par) from unit path stats.

        Why: Scales unit paths by current moneyness (S_t / S_0) so barrier checks
        and terminal payoffs reflect any bumped spot price immediately.
        """
        moneyness_ratios = np.asarray(spot_prices, dtype=float) / np.asarray(
            initial_spots, dtype=float
        )
        barrier_ratios = np.asarray(barrier_levels, dtype=float) / np.asarray(
            initial_spots, dtype=float
        )

        scaled_terminals = unit_terminals * moneyness_ratios

        if barrier_already_breached:
            knocked_in = np.ones(unit_terminals.shape[0], dtype=bool)
        elif is_american:
            scaled_minima = unit_minima * moneyness_ratios
            knocked_in = np.any(scaled_minima <= barrier_ratios, axis=1)
        else:
            knocked_in = np.any(scaled_terminals <= barrier_ratios, axis=1)

        worst_of_terminal = np.min(scaled_terminals, axis=1)
        put_payoff_pct = np.maximum(
            PAR_REDEMPTION_FACTOR - worst_of_terminal, ZERO_FLOAT
        )
        realized_payoffs = np.where(knocked_in, put_payoff_pct, ZERO_FLOAT)

        discount_factor = float(np.exp(-risk_free_rate * remaining_tenor_years))
        return discount_factor * float(np.mean(realized_payoffs))

    def _compute_spot_deltas_and_gammas(
        self,
        base_dip: float,
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        unit_minima: np.ndarray,
        unit_terminals: np.ndarray,
        risk_free_rate: float,
        remaining_tenor_years: float,
        barrier_already_breached: bool,
        is_american: bool,
    ) -> Tuple[List[float], List[float]]:
        """
        Computes cash Delta and diagonal Gamma for each stock via central bumps.

        Why: Keeps single-stock spot perturbations separate from cross-asset terms.
        """
        deltas: List[float] = []
        gammas: List[float] = []
        eps_s = self._price_bump_ratio

        for i in range(len(spot_prices)):
            spots_up = list(spot_prices)
            spots_down = list(spot_prices)
            spots_up[i] = spot_prices[i] * (PAR_REDEMPTION_FACTOR + eps_s)
            spots_down[i] = spot_prices[i] * (PAR_REDEMPTION_FACTOR - eps_s)

            dip_up = self._evaluate_dip_from_statistics(
                spots_up,
                initial_spots,
                barrier_levels,
                unit_minima,
                unit_terminals,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            dip_down = self._evaluate_dip_from_statistics(
                spots_down,
                initial_spots,
                barrier_levels,
                unit_minima,
                unit_terminals,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )

            delta_i = (dip_up - dip_down) / (CENTRAL_DIFF_DIVISOR * eps_s)
            gamma_i = (
                dip_up - CENTRAL_DIFF_DIVISOR * base_dip + dip_down
            ) / (eps_s ** 2)

            deltas.append(float(delta_i))
            gammas.append(float(gamma_i))

        return deltas, gammas

    def _compute_cross_gamma_matrix(
        self,
        diagonal_gammas: Sequence[float],
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        unit_minima: np.ndarray,
        unit_terminals: np.ndarray,
        risk_free_rate: float,
        remaining_tenor_years: float,
        barrier_already_breached: bool,
        is_american: bool,
    ) -> np.ndarray:
        """
        Computes the symmetric Cross-Gamma matrix for all pairs of basket stocks.

        Why: Measures how a price move in one stock changes the Delta hedge needed
        for the other stocks in a worst-of basket.
        """
        num_assets = len(spot_prices)
        cross_gamma_matrix = np.diag(np.asarray(diagonal_gammas, dtype=float))
        eps_s = self._price_bump_ratio

        for i in range(num_assets):
            for j in range(i + 1, num_assets):
                spots_pp = list(spot_prices)
                spots_pm = list(spot_prices)
                spots_mp = list(spot_prices)
                spots_mm = list(spot_prices)

                spots_pp[i] *= PAR_REDEMPTION_FACTOR + eps_s
                spots_pp[j] *= PAR_REDEMPTION_FACTOR + eps_s

                spots_pm[i] *= PAR_REDEMPTION_FACTOR + eps_s
                spots_pm[j] *= PAR_REDEMPTION_FACTOR - eps_s

                spots_mp[i] *= PAR_REDEMPTION_FACTOR - eps_s
                spots_mp[j] *= PAR_REDEMPTION_FACTOR + eps_s

                spots_mm[i] *= PAR_REDEMPTION_FACTOR - eps_s
                spots_mm[j] *= PAR_REDEMPTION_FACTOR - eps_s

                v_pp = self._evaluate_dip_from_statistics(
                    spots_pp,
                    initial_spots,
                    barrier_levels,
                    unit_minima,
                    unit_terminals,
                    risk_free_rate,
                    remaining_tenor_years,
                    barrier_already_breached,
                    is_american,
                )
                v_pm = self._evaluate_dip_from_statistics(
                    spots_pm,
                    initial_spots,
                    barrier_levels,
                    unit_minima,
                    unit_terminals,
                    risk_free_rate,
                    remaining_tenor_years,
                    barrier_already_breached,
                    is_american,
                )
                v_mp = self._evaluate_dip_from_statistics(
                    spots_mp,
                    initial_spots,
                    barrier_levels,
                    unit_minima,
                    unit_terminals,
                    risk_free_rate,
                    remaining_tenor_years,
                    barrier_already_breached,
                    is_american,
                )
                v_mm = self._evaluate_dip_from_statistics(
                    spots_mm,
                    initial_spots,
                    barrier_levels,
                    unit_minima,
                    unit_terminals,
                    risk_free_rate,
                    remaining_tenor_years,
                    barrier_already_breached,
                    is_american,
                )

                cross_gamma_ij = (v_pp - v_pm - v_mp + v_mm) / (
                    CROSS_GAMMA_DIVISOR * (eps_s ** 2)
                )
                cross_gamma_matrix[i, j] = float(cross_gamma_ij)
                cross_gamma_matrix[j, i] = float(cross_gamma_ij)

        return cross_gamma_matrix

    def _compute_vega_and_vanna(
        self,
        correlated_shocks: np.ndarray,
        spot_prices: Sequence[float],
        initial_spots: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        remaining_tenor_years: float,
        barrier_already_breached: bool,
        is_american: bool,
    ) -> Tuple[List[float], List[float]]:
        """
        Computes per-stock Vega and Vanna for a +1% absolute volatility bump.

        Why: Measures how volatility jumps change both the option value (Vega)
        and the required equity hedge ratio (Vanna).
        """
        vegas: List[float] = []
        vannas: List[float] = []
        eps_s = self._price_bump_ratio
        eps_vol = self._vol_bump_absolute

        for i in range(len(spot_prices)):
            vols_up = list(volatilities)
            vols_down = list(volatilities)
            vols_up[i] = volatilities[i] + eps_vol
            vols_down[i] = max(MIN_VOLATILITY_FLOOR, volatilities[i] - eps_vol)

            min_vol_up, term_vol_up = self._simulate_unit_path_statistics(
                correlated_shocks,
                risk_free_rate,
                dividend_yields,
                vols_up,
                remaining_tenor_years,
            )
            min_vol_down, term_vol_down = self._simulate_unit_path_statistics(
                correlated_shocks,
                risk_free_rate,
                dividend_yields,
                vols_down,
                remaining_tenor_years,
            )

            dip_vol_up = self._evaluate_dip_from_statistics(
                spot_prices,
                initial_spots,
                barrier_levels,
                min_vol_up,
                term_vol_up,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            dip_vol_down = self._evaluate_dip_from_statistics(
                spot_prices,
                initial_spots,
                barrier_levels,
                min_vol_down,
                term_vol_down,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )

            vega_i = (dip_vol_up - dip_vol_down) / CENTRAL_DIFF_DIVISOR
            vegas.append(float(vega_i))

            spots_up = list(spot_prices)
            spots_down = list(spot_prices)
            spots_up[i] *= PAR_REDEMPTION_FACTOR + eps_s
            spots_down[i] *= PAR_REDEMPTION_FACTOR - eps_s

            dip_up_vup = self._evaluate_dip_from_statistics(
                spots_up,
                initial_spots,
                barrier_levels,
                min_vol_up,
                term_vol_up,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            dip_down_vup = self._evaluate_dip_from_statistics(
                spots_down,
                initial_spots,
                barrier_levels,
                min_vol_up,
                term_vol_up,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            delta_vol_up = (dip_up_vup - dip_down_vup) / (
                CENTRAL_DIFF_DIVISOR * eps_s
            )

            dip_up_vdn = self._evaluate_dip_from_statistics(
                spots_up,
                initial_spots,
                barrier_levels,
                min_vol_down,
                term_vol_down,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            dip_down_vdn = self._evaluate_dip_from_statistics(
                spots_down,
                initial_spots,
                barrier_levels,
                min_vol_down,
                term_vol_down,
                risk_free_rate,
                remaining_tenor_years,
                barrier_already_breached,
                is_american,
            )
            delta_vol_down = (dip_up_vdn - dip_down_vdn) / (
                CENTRAL_DIFF_DIVISOR * eps_s
            )

            vanna_i = (delta_vol_up - delta_vol_down) / CENTRAL_DIFF_DIVISOR
            vannas.append(float(vanna_i))

        return vegas, vannas

    @staticmethod
    def _calculate_fixed_leg_pv(
        risk_free_rate: float,
        remaining_tenor_years: float,
        coupon_rate: float,
        coupon_frequency: str = "quarterly",
    ) -> float:
        """
        Computes the present value of the principal and remaining BRC coupons.

        Why: Needed to report total BRC note value (bond floor minus DIP value).
        """
        if remaining_tenor_years <= ZERO_FLOAT:
            return PAR_REDEMPTION_FACTOR

        principal_pv = float(np.exp(-risk_free_rate * remaining_tenor_years))
        if coupon_rate <= ZERO_FLOAT:
            return principal_pv

        freq_clean = coupon_frequency.lower().strip()
        if freq_clean == "quarterly":
            periods = QUARTERLY_PERIODS_PER_YEAR
        elif freq_clean in ("semiannually", "semi-annually"):
            periods = SEMIANNUAL_PERIODS_PER_YEAR
        else:
            periods = ANNUAL_PERIODS_PER_YEAR

        period_length = PAR_REDEMPTION_FACTOR / float(periods)
        remaining_payments = max(
            1, int(np.ceil(remaining_tenor_years * periods))
        )
        payment_times = np.array(
            [
                remaining_tenor_years - idx * period_length
                for idx in range(remaining_payments)
                if remaining_tenor_years - idx * period_length > PAYMENT_TIME_EPSILON
            ]
        )
        if payment_times.size == 0:
            return principal_pv

        coupon_pv = float(
            np.sum(
                (coupon_rate / periods) * np.exp(-risk_free_rate * payment_times)
            )
        )
        return principal_pv + coupon_pv

    def _compute_base_dip_and_spot_greeks(
        self,
        spot_prices: Sequence[float],
        reference_spots: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        remaining_tenor_years: float,
        barrier_already_breached: bool,
        is_american: bool,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, List[float], List[float]]:
        """
        Runs shared validation, CRN path generation, base DIP pricing, and spot Greeks.

        Why: Avoids duplicating the core simulation setup between full Greek
        snapshots and Delta-only lookups.
        """
        self._validate_inputs(
            spot_prices=spot_prices,
            initial_spots=reference_spots,
            barrier_levels=barrier_levels,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
            correlation_matrix=correlation_matrix,
            remaining_tenor_years=remaining_tenor_years,
        )

        num_assets = len(spot_prices)
        time_steps = max(
            1, int(round(remaining_tenor_years * TRADING_DAYS_PER_YEAR))
        )
        correlated_shocks = self._generate_correlated_shocks(
            num_assets=num_assets,
            time_steps=time_steps,
            correlation_matrix=correlation_matrix,
        )
        base_minima, base_terminals = self._simulate_unit_path_statistics(
            correlated_shocks=correlated_shocks,
            risk_free_rate=risk_free_rate,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
            remaining_tenor_years=remaining_tenor_years,
        )
        base_dip = self._evaluate_dip_from_statistics(
            spot_prices=spot_prices,
            initial_spots=reference_spots,
            barrier_levels=barrier_levels,
            unit_minima=base_minima,
            unit_terminals=base_terminals,
            risk_free_rate=risk_free_rate,
            remaining_tenor_years=remaining_tenor_years,
            barrier_already_breached=barrier_already_breached,
            is_american=is_american,
        )
        deltas, gammas = self._compute_spot_deltas_and_gammas(
            base_dip=base_dip,
            spot_prices=spot_prices,
            initial_spots=reference_spots,
            barrier_levels=barrier_levels,
            unit_minima=base_minima,
            unit_terminals=base_terminals,
            risk_free_rate=risk_free_rate,
            remaining_tenor_years=remaining_tenor_years,
            barrier_already_breached=barrier_already_breached,
            is_american=is_american,
        )
        return correlated_shocks, base_minima, base_terminals, base_dip, deltas, gammas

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
        coupon_rate: float = ZERO_FLOAT,
        coupon_frequency: str = "quarterly",
        barrier_already_breached: bool = False,
        is_american: bool = True,
    ) -> BasketGreeksSnapshot:
        """
        Calculates all first- and second-order Greeks for a worst-of BRC basket.

        Why: Combines spot, cross-asset, and volatility bump results into one
        immutable snapshot used by the daily hedging simulator.
        """
        reference_spots = (
            list(initial_spots) if initial_spots is not None else list(spot_prices)
        )
        (
            correlated_shocks,
            base_minima,
            base_terminals,
            base_dip,
            deltas,
            gammas,
        ) = self._compute_base_dip_and_spot_greeks(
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

        cross_gamma_matrix = self._compute_cross_gamma_matrix(
            diagonal_gammas=gammas,
            spot_prices=spot_prices,
            initial_spots=reference_spots,
            barrier_levels=barrier_levels,
            unit_minima=base_minima,
            unit_terminals=base_terminals,
            risk_free_rate=risk_free_rate,
            remaining_tenor_years=remaining_tenor_years,
            barrier_already_breached=barrier_already_breached,
            is_american=is_american,
        )

        vegas, vannas = self._compute_vega_and_vanna(
            correlated_shocks=correlated_shocks,
            spot_prices=spot_prices,
            initial_spots=reference_spots,
            barrier_levels=barrier_levels,
            risk_free_rate=risk_free_rate,
            dividend_yields=dividend_yields,
            volatilities=volatilities,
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

        return BasketGreeksSnapshot(
            dip_value_pct=base_dip,
            brc_value_pct=fixed_leg_pv - base_dip,
            deltas=deltas,
            gammas=gammas,
            cross_gamma_matrix=cross_gamma_matrix,
            vegas=vegas,
            vannas=vannas,
        )

    def calculate_basket_deltas(
        self,
        spot_prices: Sequence[float],
        barrier_levels: Sequence[float],
        risk_free_rate: float,
        dividend_yields: Sequence[float],
        volatilities: Sequence[float],
        correlation_matrix: np.ndarray,
        remaining_tenor_years: float,
        initial_spots: Optional[Sequence[float]] = None,
        barrier_already_breached: bool = False,
        is_american: bool = True,
    ) -> List[float]:
        """
        Lightweight helper that returns only spot Deltas without Vega/Vanna bumps.

        Why: Faster when only share hedge ratios are needed.
        """
        reference_spots = (
            list(initial_spots) if initial_spots is not None else list(spot_prices)
        )
        _, _, _, _, deltas, _ = self._compute_base_dip_and_spot_greeks(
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
        return deltas

    def calculate_single_asset_greeks(
        self,
        spot_price: float,
        barrier_level: float,
        risk_free_rate: float,
        dividend_yield: float,
        volatility: float,
        remaining_tenor_years: float,
        initial_spot: Optional[float] = None,
        coupon_rate: float = ZERO_FLOAT,
        coupon_frequency: str = "quarterly",
        barrier_already_breached: bool = False,
        is_american: bool = True,
    ) -> BasketGreeksSnapshot:
        """
        Convenience wrapper that evaluates all Greeks for a single-stock BRC.

        Why: Avoids wrapping single scalars in 1-element lists in caller code.
        """
        unit_correlation = np.array([[PAR_REDEMPTION_FACTOR]], dtype=float)
        ref_spot = initial_spot if initial_spot is not None else spot_price

        return self.calculate_basket_greeks(
            spot_prices=[spot_price],
            barrier_levels=[barrier_level],
            risk_free_rate=risk_free_rate,
            dividend_yields=[dividend_yield],
            volatilities=[volatility],
            correlation_matrix=unit_correlation,
            remaining_tenor_years=remaining_tenor_years,
            initial_spots=[ref_spot],
            coupon_rate=coupon_rate,
            coupon_frequency=coupon_frequency,
            barrier_already_breached=barrier_already_breached,
            is_american=is_american,
        )