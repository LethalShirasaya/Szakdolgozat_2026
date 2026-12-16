"""
Script: scripts/build_fingpt_sentiment.py
Description: Downloads 2022-2025 US stock news headlines from Hugging Face
             for the 30 universe stocks, prints yearly coverage stats, and
             scores daily headlines locally using LocalFinGPTAnalyzer.
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.news_data import (
    DEFAULT_MAX_DAILY_HEADLINES,
    HistoricalNewsProvider,
    SUPPLEMENTAL_2024_HF_SUBSETS,
)
from src.data.universe import UNIVERSE_BY_TICKER

DEFAULT_START_DATE = "2022-01-01"
DEFAULT_END_DATE = "2025-12-31"
FILL_2024_START_DATE = "2024-01-01"
YEAR_PREFIX_LEN = 4
BENCHMARK_TICKERS: List[str] = ["AAPL", "NVDA", "MSFT", "AMZN", "GOOGL"]


def parse_cli_arguments() -> argparse.Namespace:
    """Parses command-line flags for downloading and scoring financial news."""
    parser = argparse.ArgumentParser(
        description=(
            "Stream Hugging Face financial news and score daily headlines "
            "with LocalFinGPTAnalyzer."
        )
    )
    parser.add_argument(
        "--benchmarks",
        action="store_true",
        help="Score only the 5 benchmark tickers in Stage 2.",
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Optional ticker list (defaults to all 30 universe stocks).",
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START_DATE,
        help=f"Start date YYYY-MM-DD (default: {DEFAULT_START_DATE}).",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END_DATE,
        help=f"End date YYYY-MM-DD (default: {DEFAULT_END_DATE}).",
    )
    parser.add_argument(
        "--max-daily-headlines",
        type=int,
        default=DEFAULT_MAX_DAILY_HEADLINES,
        help=(
            "Maximum headlines scored per trading day "
            f"(default: {DEFAULT_MAX_DAILY_HEADLINES})."
        ),
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Download and cache raw news Parquet files without running FinGPT.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip downloading and score already cached raw Parquet files.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw news even if local Parquet caches already exist.",
    )
    parser.add_argument(
        "--force-rescore",
        action="store_true",
        help="Re-run FinGPT scoring even on dates already cached.",
    )
    parser.add_argument(
        "--fill-2024",
        action="store_true",
        help="Merge NYT and Reddit Finance (2024-2025) into existing raw caches.",
    )
    parser.add_argument(
        "--fill-supplemental",
        action="store_true",
        help="Merge m-ric 2024 and defeatbeta 2025 news into existing raw caches.",
    )
    return parser.parse_args()


def run_stage_1_fetch(
    provider: HistoricalNewsProvider,
    fetch_tickers: Sequence[str],
    args: argparse.Namespace,
) -> Dict[str, pd.DataFrame]:
    """Downloads or merges raw Hugging Face headlines based on CLI flags."""
    if args.fill_supplemental:
        print(
            "=== Stage 1 (Supplemental Fill): Merging m-ric 2024 + "
            f"defeatbeta 2025 for {len(fetch_tickers)} stocks (up to {args.end}) ==="
        )
        return provider.merge_supplemental_hf_datasets(
            tickers=fetch_tickers,
            end_date=args.end,
        )

    if args.fill_2024:
        print(
            f"=== Stage 1 (2024 Gap-Fill): Merging {SUPPLEMENTAL_2024_HF_SUBSETS} "
            f"for {len(fetch_tickers)} stocks ({FILL_2024_START_DATE} -> {args.end}) ==="
        )
        return provider.merge_subsets_into_raw_cache(
            tickers=fetch_tickers,
            subsets=SUPPLEMENTAL_2024_HF_SUBSETS,
            start_date=FILL_2024_START_DATE,
            end_date=args.end,
        )

    print(
        f"=== Stage 1: Streaming Hugging Face news for {len(fetch_tickers)} stocks "
        f"({args.start} -> {args.end}) ==="
    )
    return provider.download_universe_news(
        tickers=fetch_tickers,
        start_date=args.start,
        end_date=args.end,
        force_reload=args.force_download,
    )


def print_coverage_summary(raw_map: Dict[str, pd.DataFrame]) -> None:
    """Prints headline and unique-day counts per ticker broken down by year."""
    print("\n--- Stage 1 Coverage Summary (by year) ---")
    for sym in sorted(raw_map.keys()):
        df = raw_map[sym]
        if df.empty:
            print(f"  {sym:5s}: 0 headlines")
            continue

        yr_counts = (
            df["effective_date"]
            .str[:YEAR_PREFIX_LEN]
            .value_counts()
            .sort_index()
            .to_dict()
        )
        n_days = df["effective_date"].nunique()
        print(
            f"  {sym:5s}: {len(df):6,} headlines | {n_days:4,} days | {yr_counts}"
        )


def run_stage_2_scoring(
    provider: HistoricalNewsProvider,
    score_tickers: Sequence[str],
    max_daily_headlines: int,
    force_rescore: bool,
) -> None:
    """Scores cached raw headlines per ticker using the local FinGPT model."""
    print(
        f"\n=== Stage 2: Scoring {len(score_tickers)} stocks with "
        f"LocalFinGPTAnalyzer (cap={max_daily_headlines}/day) ==="
    )
    for idx, sym in enumerate(score_tickers, start=1):
        try:
            scored_df = provider.score_ticker_history(
                ticker=sym,
                force_rescore=force_rescore,
            )
            print(
                f"[{idx:02d}/{len(score_tickers)}] {sym}: "
                f"{len(scored_df):,} scored days saved to Parquet cache."
            )
        except Exception as exc:
            print(f"[{idx:02d}/{len(score_tickers)}] {sym} SCORING FAILED: {exc}")


def main() -> None:
    """Runs Stage 1 (news streaming) and Stage 2 (local FinGPT scoring)."""
    args = parse_cli_arguments()
    all_universe = sorted(UNIVERSE_BY_TICKER.keys())

    # Stream all 30 stocks together by default (same network cost as 5 stocks)
    fetch_tickers = (
        [t.upper() for t in args.tickers] if args.tickers else all_universe
    )
    if args.benchmarks:
        score_tickers = BENCHMARK_TICKERS
    elif args.tickers:
        score_tickers = [t.upper() for t in args.tickers]
    else:
        score_tickers = all_universe

    provider = HistoricalNewsProvider(
        max_daily_headlines=args.max_daily_headlines
    )

    if not args.score_only:
        raw_map = run_stage_1_fetch(provider, fetch_tickers, args)
        print_coverage_summary(raw_map)

    if args.fetch_only:
        print("\nFetch-only completed. Run with --score-only next to score.")
        return

    run_stage_2_scoring(
        provider=provider,
        score_tickers=score_tickers,
        max_daily_headlines=args.max_daily_headlines,
        force_rescore=args.force_rescore,
    )


if __name__ == "__main__":
    main()