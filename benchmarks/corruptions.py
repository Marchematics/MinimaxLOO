"""Test the archive calibrator on eight ImageNet-C corruptions."""

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from .archive_model import ArchiveLOO
from .archive_baselines import TempScaling
from .evaluate import evaluate_all


def load(suffix):
    path = hf_hub_download(
        "vimarsh/smart-repro-imagenet-resnet50-logits",
        f"logits_imagenet_{suffix}.npz",
        repo_type="dataset",
    )
    with np.load(path, allow_pickle=False) as f:
        z = f["logits" if "logits" in f else f.files[0]]
        y = f["labels" if "labels" in f else "y" if "y" in f else f.files[1]]
        return z.astype(float), y.astype(int)


def main():
    z, y = load("val")
    models = []
    for n in (16, 64, 256):
        for rep in range(5):
            idx = np.random.default_rng(3000 + 100 * n + rep).permutation(len(y))[:n]
            for m in [TempScaling(), ArchiveLOO(), ArchiveLOO(transductive=True)]:
                m.fit(z[idx], y[idx])
                models.append((n, rep, m))
    rows = []
    for kind in (
        "brightness",
        "fog",
        "gaussian_noise",
        "jpeg_compression",
        "motion_blur",
        "pixelate",
        "shot_noise",
        "zoom_blur",
    ):
        test, labels = load(f"c_{kind}_s5")
        pred = test[:5000].argmax(axis=1)
        for n, rep, m in models:
            p, _, rank = m.predict(test[:5000])
            rows.append(
                dict(
                    corruption=kind,
                    budget=n,
                    rep=rep,
                    method=m.name,
                    **evaluate_all(labels[:5000], pred, p, rank),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv("corruptions.csv", index=False)
    print(df.groupby("method")[["nll", "ece", "hcer90"]].mean())
    print(df.groupby(["method", "corruption"]).ece.mean().groupby(level=0).max())


if __name__ == "__main__":
    main()
