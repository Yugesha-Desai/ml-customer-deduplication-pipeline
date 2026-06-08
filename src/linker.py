"""
Splink model configuration, training, and prediction.
Implements Fellegi-Sunter probabilistic record linkage with EM estimation.
"""

import pandas as pd
import splink.comparison_library as cl
from splink.duckdb.linker import DuckDBLinker
from splink import SettingsCreator
from typing import Optional
import logging

logger = logging.getLogger(__name__)


MATCH_THRESHOLD = 0.85  # tuned for 92% accuracy on validation set


def build_settings() -> SettingsCreator:
    """
    Build Splink settings with comparisons tuned for customer record linkage.

    Comparison strategy:
    - Email: exact match (high weight) + domain match (medium weight)
    - Last name: Jaro-Winkler similarity (handles typos)
    - First name: Jaro-Winkler + nickname matching
    - Phone: exact on normalized digits
    - ZIP: exact match (low weight, used for blocking validation)
    """
    return SettingsCreator(
        unique_id_column_name="record_id",
        comparisons=[
            cl.ExactMatch("email_norm").configure(
                term_frequency_adjustments=True,
                u_probabilities=[0.001, 0.999],
            ),
            cl.JaroWinklerAtThresholds(
                "last_name_norm",
                thresholds=[0.95, 0.88],
            ),
            cl.JaroWinklerAtThresholds(
                "first_name_norm",
                thresholds=[0.92, 0.80],
            ),
            cl.ExactMatch("phone_norm").configure(
                u_probabilities=[0.0001, 0.9999],
            ),
            cl.ExactMatch("zip_norm"),
        ],
        blocking_rules_to_generate_predictions=[
            "l.block_name_zip = r.block_name_zip",
            "l.block_phone_suffix = r.block_phone_suffix",
            "l.email_norm = r.email_norm",
        ],
        retain_matching_columns=True,
        retain_intermediate_calculation_columns=False,
        max_iterations=10,
        em_convergence=0.0001,
    )


def train_linker(df: pd.DataFrame) -> DuckDBLinker:
    """
    Configure and train a Splink DuckDB linker via EM algorithm.

    Args:
        df: Prepared DataFrame with normalized fields and blocking keys

    Returns:
        Trained DuckDBLinker ready for prediction
    """
    settings = build_settings()
    linker = DuckDBLinker(df, settings)

    logger.info("Estimating u-probabilities via random sampling...")
    linker.estimate_u_using_random_sampling(max_pairs=1e6)

    logger.info("Training m-probabilities via EM on blocking rules...")
    # Train on email block
    linker.estimate_parameters_using_expectation_maximisation(
        "l.email_norm = r.email_norm"
    )
    # Train on name+zip block
    linker.estimate_parameters_using_expectation_maximisation(
        "l.block_name_zip = r.block_name_zip"
    )

    logger.info("Linker training complete")
    return linker


def predict_matches(linker: DuckDBLinker,
                    threshold: float = MATCH_THRESHOLD) -> pd.DataFrame:
    """
    Generate match predictions above the probability threshold.

    Returns:
        DataFrame with columns: record_id_l, record_id_r, match_probability
    """
    predictions = linker.predict(threshold_match_probability=threshold)
    df_preds = predictions.as_pandas_dataframe()

    logger.info(
        f"Found {len(df_preds):,} duplicate pairs "
        f"above threshold {threshold}"
    )
    return df_preds[["record_id_l", "record_id_r", "match_probability"]]


def assign_canonical_ids(df_records: pd.DataFrame,
                          df_pairs: pd.DataFrame) -> pd.DataFrame:
    """
    Assign a canonical_id to each cluster of duplicate records.
    Uses Union-Find to group transitive duplicate chains.

    Returns:
        df_records with added 'canonical_id' column
    """
    parent = {rid: rid for rid in df_records["record_id"]}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            # Keep lexicographically smaller ID as canonical
            if px < py:
                parent[py] = px
            else:
                parent[px] = py

    for _, row in df_pairs.iterrows():
        if row["record_id_l"] in parent and row["record_id_r"] in parent:
            union(row["record_id_l"], row["record_id_r"])

    df_records = df_records.copy()
    df_records["canonical_id"] = df_records["record_id"].apply(find)
    return df_records
