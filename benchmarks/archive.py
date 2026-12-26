"""Evaluate fixed score archives from a CSV split manifest."""

import argparse
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .archive_baselines import get_all_16_baselines
from .archive_model import ArchiveLOO
from .evaluate import evaluate_all
from .decisions import operating_points


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return data["logits"], data["y_true"]


def run(row):
    z, y = load(row.source)
    n, rep = int(row.budget), int(row.rep)
    if n < 4 or n > len(y):
        raise ValueError(f"Invalid calibration size: {n}")
    if row.target:
        test, labels = load(row.target)
        seed = n * 997 + rep * 31 + abs(hash(row.pair + row.model)) % 100000
        idx = np.random.default_rng(seed).choice(len(y), n, replace=False)
    else:
        seed = n * 1009 + rep * 37 + abs(hash(Path(row.source).name)) % 100000
        perm = np.random.default_rng(seed).permutation(len(y))
        idx, te = perm[:n], perm[n : n + 1500]
        test, labels = z[te], y[te]
    if not len(labels) or test.shape[1] != z.shape[1]:
        raise ValueError("Expected nonempty test data and matching classes.")
    pred = test.argmax(1)
    for method in get_all_16_baselines() + [
        ArchiveLOO(),
        ArchiveLOO(transductive=True),
    ]:
        method.fit(z[idx], y[idx])
        p, _, score = method.predict(test)
        yield dict(
            source=row.source,
            target=row.target,
            track=row.track,
            budget=n,
            rep=rep,
            method=method.name,
            **evaluate_all(labels, pred, p, score),
            **operating_points(labels == pred, score),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--output", default="archive_results.csv")
    args = parser.parse_args()
    if not os.getenv("PYTHONHASHSEED", "").isdigit():
        parser.error(
            "Set PYTHONHASHSEED=0 before starting Python for repeatable splits."
        )
    grid = pd.read_csv(args.manifest, keep_default_na=False, dtype=str)
    required = {"source", "target", "track", "pair", "model", "budget", "rep"}
    if grid.empty or not required.issubset(grid.columns):
        parser.error("Expected rows with columns: " + ", ".join(sorted(required)))
    rows = [r for item in grid.itertuples() for r in run(item)]
    df = pd.DataFrame(rows)
    df.to_csv(args.output, index=False)
    print(
        df.groupby([df.target.ne(""), "method"])[
            ["nll", "brier", "ece", "aurc", "auroc"]
        ].mean()
    )
    means = (
        df[df.target.eq("")]
        .groupby(["source", "track", "method", "budget"])[
            ["nll", "brier", "aurc", "auroc"]
        ]
        .mean()
    )
    for n in (16, 32, 64):
        if n not in means.index.get_level_values(
            "budget"
        ) or n * 16 not in means.index.get_level_values("budget"):
            continue
        ours = means.xs(("MinimaxLOO", n), level=("method", "budget"))
        for method in ("TempScaling", "EnsembleTS", "VectorScaling", "pNML", "SMART"):
            other = means.xs((method, 16 * n), level=("method", "budget"))
            delta = (ours - other).dropna()
            wins = delta[["nll", "brier", "aurc"]].lt(0).all(axis=1) & delta.auroc.gt(0)
            print(
                n,
                method,
                wins.agg(["sum", "count"]),
                wins.groupby(level="track").agg(["sum", "count"]),
            )


if __name__ == "__main__":
    main()
