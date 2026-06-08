"""
End-to-end deduplication orchestrator.
Runs the full pipeline: prep → train → predict → canonical ID assignment → export.
"""

import pandas as pd
import logging
import time
import argparse

from src.data_prep import prepare_records, generate_sample_customers
from src.linker import train_linker, predict_matches, assign_canonical_ids
from src.evaluation import evaluate_predictions

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s"
)


def run_deduplication(
    input_path: str = None,
    output_path: str = "data/canonical_ids.csv",
    match_threshold: float = 0.85,
    ground_truth_path: str = None,
    demo_mode: bool = False,
) -> dict:
    """
    Full deduplication pipeline.

    Args:
        input_path:         Path to raw customer CSV (or None for demo data)
        output_path:        Where to write canonical ID mapping
        match_threshold:    Splink match probability threshold (default 0.85)
        ground_truth_path:  Optional labeled pairs CSV for evaluation
        demo_mode:          Use synthetic data if True

    Returns:
        dict with run statistics
    """
    wall_start = time.time()

    # ── 1. Load & Prepare ──────────────────────────────────────────────────
    if demo_mode or input_path is None:
        logger.info("Demo mode: generating 10K synthetic customer records...")
        df_raw = generate_sample_customers(n=10_000, dupe_rate=0.08)
    else:
        logger.info(f"Loading records from {input_path}...")
        df_raw = pd.read_csv(input_path)

    logger.info(f"Raw records: {len(df_raw):,}")
    df_prepped = prepare_records(df_raw)
    logger.info(f"Prepared records: {len(df_prepped):,}")

    # ── 2. Train Linker ────────────────────────────────────────────────────
    logger.info("Training Splink probabilistic linker...")
    linker = train_linker(df_prepped)

    # ── 3. Predict Matches ─────────────────────────────────────────────────
    logger.info(f"Predicting duplicate pairs (threshold={match_threshold})...")
    df_pairs = predict_matches(linker, threshold=match_threshold)
    logger.info(f"Duplicate pairs found: {len(df_pairs):,}")

    # ── 4. Assign Canonical IDs ────────────────────────────────────────────
    logger.info("Assigning canonical IDs via Union-Find clustering...")
    df_result = assign_canonical_ids(df_prepped, df_pairs)

    n_clusters = df_result["canonical_id"].nunique()
    n_dupes = len(df_result) - n_clusters
    logger.info(f"Unique entities: {n_clusters:,} (removed {n_dupes:,} duplicate records)")

    # ── 5. Export ──────────────────────────────────────────────────────────
    canonical_map = df_result[["record_id", "canonical_id"]].copy()
    canonical_map.to_csv(output_path, index=False)
    logger.info(f"Canonical ID map saved to {output_path}")

    # ── 6. Evaluate (if ground truth provided) ─────────────────────────────
    eval_results = {}
    if ground_truth_path:
        df_gt = pd.read_csv(ground_truth_path)
        eval_results = evaluate_predictions(df_pairs, df_gt)
        logger.info(
            f"Evaluation — Precision: {eval_results['precision']:.1%}, "
            f"Recall: {eval_results['recall']:.1%}, "
            f"F1: {eval_results['f1']:.1%}"
        )

    elapsed = round(time.time() - wall_start, 2)
    stats = {
        "input_records": len(df_raw),
        "prepared_records": len(df_prepped),
        "duplicate_pairs": len(df_pairs),
        "unique_entities": n_clusters,
        "duplicates_removed": n_dupes,
        "elapsed_seconds": elapsed,
        **eval_results,
    }

    _print_summary(stats)
    return stats


def _print_summary(stats: dict):
    print("\n" + "=" * 50)
    print("DEDUPLICATION SUMMARY")
    print("=" * 50)
    for k, v in stats.items():
        if isinstance(v, float) and 0 < v < 1:
            print(f"  {k:<25} {v:.1%}")
        elif isinstance(v, float):
            print(f"  {k:<25} {v:.2f}s")
        else:
            print(f"  {k:<25} {v:,}" if isinstance(v, int) else f"  {k:<25} {v}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ML deduplication pipeline")
    parser.add_argument("--input", default=None, help="Path to input CSV")
    parser.add_argument("--output", default="data/canonical_ids.csv")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--ground-truth", default=None)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    run_deduplication(
        input_path=args.input,
        output_path=args.output,
        match_threshold=args.threshold,
        ground_truth_path=args.ground_truth,
        demo_mode=args.demo or args.input is None,
    )
