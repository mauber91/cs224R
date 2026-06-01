"""Feature extraction shared by lightweight routing policies."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

FEATURE_NAMES: tuple[str, ...] = (
    "prompt_length",
    "n_tests",
    "signature_count",
    "mentions_sort",
    "mentions_list",
    "mentions_string",
    "mentions_recursion",
    "mentions_graph_or_tree",
    "mentions_math_or_prime",
)


def extract_prompt_features(prompt: str, n_tests: int) -> np.ndarray:
    """Extract the milestone's cheap prompt-only routing features."""
    p = prompt.lower()
    return np.array(
        [
            len(prompt),
            n_tests,
            len(re.findall(r"def\s+\w+", prompt)),
            int("sort" in p),
            int("list" in p),
            int("string" in p or "str" in p),
            int("recurs" in p),
            int("graph" in p or "tree" in p),
            int("math" in p or "prime" in p),
        ],
        dtype=float,
    )


def build_prompt_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """Build one prompt-feature row per logged routing task."""
    return np.vstack(
        [
            extract_prompt_features(
                str(row["prompt"]),
                int(row.get("cheap_tests_total", 3)),
            )
            for _, row in df.iterrows()
        ]
    )

