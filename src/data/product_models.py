"""
Module: src.data.product_models
Description: Defines the core data classes for single-stock and multi-asset
             Barrier Reverse Convertible (BRC) structured products.
"""

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import List, Optional

DEFAULT_DIVIDEND_YIELD = 0.0


class BrcType(Enum):
    """Supported Barrier Reverse Convertible product types."""

    STANDARD = "standard_brc"
    AUTOCALLABLE = "autocallable_brc"
    CALLABLE = "callable_brc"
    TRIGGER = "trigger_brc"


@dataclass(frozen=True)
class UnderlyingAsset:
    """
    Stores the contract terms and market parameters for one underlying stock.

    Attributes:
        ticker: Stock ticker symbol (e.g., 'TSLA').
        reference_level: Initial stock price at issuance (S_0).
        strike_price: Strike price (K, usually 100% of S_0).
        barrier_level: Knock-in barrier price in dollars (B).
        barrier_percent: Barrier as a share of S_0 (e.g., 0.65 = 65%).
        annualized_volatility: Volatility estimate used at issuance.
        dividend_yield: Annual continuous dividend yield as a decimal.
        company_name: Full company name for display in charts and tables.
    """

    ticker: str
    reference_level: float
    strike_price: float
    barrier_level: float
    barrier_percent: float
    annualized_volatility: float
    dividend_yield: float = DEFAULT_DIVIDEND_YIELD
    company_name: str = ""


@dataclass(frozen=True)
class StructuredBrcTerms:
    """
    Immutable contract specification for both single-stock and worst-of BRCs.

    Why: Storing underlyings as a list lets single-asset (N=1) and multi-asset
    worst-of (N>1) products use the exact same pricing and hedging code.

    Attributes:
        isin: Contract identifier string.
        product_type: BRC variant (Standard, Autocallable, Callable, Trigger).
        currency: Currency code (e.g., 'USD').
        nominal_value: Face value per certificate (typically 1,000.0).
        coupon_rate: Annual coupon rate as a decimal (e.g., 0.125 = 12.5%).
        coupon_frequency: Payment schedule ('quarterly', 'semi-annually', 'annually').
        initial_fixing_date: Issuance date (t = 0).
        final_fixing_date: Maturity date (t = T).
        tenor_years: Contract length in years (e.g., 1.5 for 18 months).
        risk_free_rate: Risk-free interest rate at issuance.
        issuer_margin: Bank fee subtracted from par value (e.g., 0.015 = 1.5%).
        underlyings: List of 1 to 3 underlying stocks.
        is_american_barrier: True for continuous barrier, False for maturity-only.
        autocall_trigger_percent: Early redemption level (e.g., 1.00 = 100%), if any.
        observation_dates: Scheduled dates for autocall or issuer call checks.
    """

    isin: str
    product_type: BrcType
    currency: str
    nominal_value: float
    coupon_rate: float
    coupon_frequency: str
    initial_fixing_date: date
    final_fixing_date: date
    tenor_years: float
    risk_free_rate: float
    issuer_margin: float
    underlyings: List[UnderlyingAsset]
    is_american_barrier: bool = True
    autocall_trigger_percent: Optional[float] = None
    observation_dates: List[date] = field(default_factory=list)

    @property
    def is_worst_of(self) -> bool:
        """Returns True if the BRC depends on more than one underlying stock."""
        return len(self.underlyings) > 1

    @property
    def primary_asset(self) -> UnderlyingAsset:
        """Returns the first (or only) underlying asset in the contract."""
        return self.underlyings[0]