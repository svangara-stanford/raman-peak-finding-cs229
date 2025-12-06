"""
Utilities for creating reproducible train/validation/test splits.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

IndexRow = Tuple[str, int, int]


def stratified_random_split(
    index_rows: Sequence[IndexRow],
    train: float = 0.7,
    val: float = 0.15,
    test: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """
    Stratify by file identifier and generate reproducible splits.

    Parameters
    ----------
    index_rows:
        Sequence of tuples `(file_id, x, y)` identifying spectra.
    train, val, test:
        Fractions that must sum to ~1.0.  Minor floating point deviations are tolerated.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    Dict[str, List[int]]
        Keys "train", "val", "test" mapping to lists of indices referencing `index_rows`.
    """
    if not index_rows:
        return {"train": [], "val": [], "test": []}

    total = train + val + test
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"train+val+test must sum to 1.0, got {total:.4f}")

    rng = np.random.default_rng(seed)
    groups: Dict[str, List[int]] = defaultdict(list)

    for idx, (file_id, _, _) in enumerate(index_rows):
        groups[file_id].append(idx)

    train_indices: List[int] = []
    val_indices: List[int] = []
    test_indices: List[int] = []

    for indices in groups.values():
        indices = indices.copy()
        rng.shuffle(indices)

        n = len(indices)
        n_train = int(round(train * n))
        n_val = int(round(val * n))
        n_test = n - n_train - n_val

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train : n_train + n_val])
        test_indices.extend(indices[n_train + n_val :])

    return {
        "train": sorted(train_indices),
        "val": sorted(val_indices),
        "test": sorted(test_indices),
    }

