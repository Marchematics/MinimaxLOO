"""Risk, coverage and error recall from ranked predictions."""

import numpy as np


def operating_points(correct, score):
    correct, score = np.asarray(correct), np.asarray(score)
    if correct.ndim != 1 or not len(correct) or correct.shape != score.shape:
        raise ValueError("Provide equally sized nonempty vectors")
    errors = 1 - correct[np.argsort(-score, kind="stable")].astype(float)
    k = np.arange(1, len(errors) + 1)
    risk = errors.cumsum() / k
    coverage = {
        f"coverage_{level}": np.max(k[risk <= level / 100], initial=0) / len(k)
        for level in (1, 5, 10)
    }
    for level in (10, 20, 30):
        reviewed = int(np.ceil(len(k) * level / 100))
        coverage[f"recall_{level}"] = (
            errors[-reviewed:].sum() / errors.sum() if errors.sum() else np.nan
        )
    return coverage
