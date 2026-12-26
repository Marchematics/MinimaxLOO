import os, glob, time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


from benchmarks.baselines import get_modern_id_baselines, get_modern_shift_baselines
from minimax_loo import MinimaxLOO


def compute_ece(y, p, n_bins=15):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        m = (
            (p > edges[i]) & (p <= edges[i + 1])
            if i > 0
            else (p >= edges[i]) & (p <= edges[i + 1])
        )
        cnt = np.sum(m)
        if cnt > 0:
            ece += (cnt / n) * abs(np.mean(y[m]) - np.mean(p[m]))
    return float(ece)


def compute_smce(y, p, n_bins=15, sigma=0.07):
    centers = (np.arange(n_bins) + 0.5) / n_bins
    diff = (p[:, None] - centers[None, :]) / sigma
    w = np.exp(-0.5 * diff * diff)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    masses = np.maximum(w.sum(axis=0), 1e-12)
    b_conf = (w * p[:, None]).sum(axis=0) / masses
    b_acc = (w * y[:, None]).sum(axis=0) / masses
    return float(np.sum((masses / len(y)) * np.abs(b_conf - b_acc)))


def compute_aurc(y, score):
    order = np.argsort(-score)
    errs = 1.0 - y[order]
    return float(np.mean(np.cumsum(errs) / np.arange(1, len(y) + 1)))


def evaluate_all(y_true, y_pred, conf, rank_sc=None):
    y = (y_true == y_pred).astype(np.float64)
    p = np.clip(np.asarray(conf, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    rs = p if rank_sc is None else np.asarray(rank_sc, dtype=np.float64)
    return {
        "nll": float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": compute_ece(y, p),
        "smce": compute_smce(y, p),
        "aurc": compute_aurc(y, rs),
        "hcer90": float(np.mean((p >= 0.90) & (y < 0.5))),
        "auroc": float(roc_auc_score(y, rs)) if len(np.unique(y)) > 1 else 0.5,
    }


def _load_one(path):
    d = np.load(path, allow_pickle=False)
    return {
        "logits": d["logits"].astype(np.float64),
        "h": d["h"].astype(np.float64) if bool(d["has_h"][0]) else None,
        "W": d["W"].astype(np.float64) if bool(d["has_W"][0]) else None,
        "b": d["b"].astype(np.float64) if bool(d["has_b"][0]) else None,
        "y_true": d["y_true"].astype(np.int64),
        "modality": str(d["modality"]),
    }


def worker_id(ds_name):
    torch.set_num_threads(1)
    item = _load_one(f"features/{ds_name}.npz")
    z, h, W, b, y_true, mod = (
        item["logits"],
        item["h"],
        item["W"],
        item["b"],
        item["y_true"],
        item["modality"],
    )
    N, C = z.shape
    y_pred = z.argmax(1)
    rows = []
    for n in [16, 32, 64, 128, 256]:
        if N < n + 200:
            continue
        n_reps = 3
        for rep in range(n_reps):
            rng = np.random.default_rng(
                20260 + n * 97 + rep * 31 + abs(hash(ds_name)) % 10000
            )
            perm = rng.permutation(N)
            cal = perm[:n]
            te = perm[n : min(N, n + 1200)]
            zc, yc = z[cal], y_true[cal]
            zt, yt, ypt = z[te], y_true[te], y_pred[te]
            hc = h[cal] if h is not None else None
            ht = h[te] if h is not None else None

            models = get_modern_id_baselines() + [
                MinimaxLOO(transductive=False, use_rep=False),
                MinimaxLOO(transductive=False, use_rep=True),
            ]
            for mdl in models:
                try:
                    mdl.fit(zc, yc, h=hc, W=W, b=b)
                    conf, rsc = mdl.predict(zt, h=ht, W=W, b=b)
                    m = evaluate_all(yt, ypt, conf, rsc)
                    m.update(
                        {
                            "dataset": ds_name,
                            "modality": mod,
                            "C": C,
                            "n": n,
                            "rep": rep,
                            "method": mdl.name,
                            "venue": mdl.venue,
                        }
                    )
                    rows.append(m)
                except Exception as e:
                    print(f"  [WARN] {mdl.name} on {ds_name} n={n}: {e}", flush=True)
    return ds_name, rows


def worker_shift(args):
    src_name, tgt_name, sgroup = args
    torch.set_num_threads(1)
    src = _load_one(f"features/{src_name}.npz")
    tgt = _load_one(f"features/{tgt_name}.npz")
    zs, hs, W, b, ys = src["logits"], src["h"], src["W"], src["b"], src["y_true"]
    zt, ht, yt = tgt["logits"], tgt["h"], tgt["y_true"]
    ypt = zt.argmax(1)
    rows = []
    for n in [16, 32, 64, 128]:
        if len(ys) < n + 50:
            continue
        for rep in range(3):
            rng = np.random.default_rng(
                77000 + n * 41 + rep * 17 + abs(hash(src_name + tgt_name)) % 10000
            )
            cal = rng.choice(len(ys), size=n, replace=False)
            te = rng.choice(len(yt), size=min(1200, len(yt)), replace=False)
            zc, yc = zs[cal], ys[cal]
            hc = hs[cal] if hs is not None else None
            z_te, y_te, yp_te = zt[te], yt[te], ypt[te]
            h_te = ht[te] if ht is not None else None

            models = get_modern_shift_baselines() + [
                MinimaxLOO(transductive=False, use_rep=False),
                MinimaxLOO(transductive=False, use_rep=True),
                MinimaxLOO(transductive=True, use_rep=True),
            ]
            for mdl in models:
                try:
                    mdl.fit(zc, yc, h=hc, W=W, b=b, logits_te=z_te, h_te=h_te)
                    conf, rsc = mdl.predict(z_te, h=h_te, W=W, b=b)
                    m = evaluate_all(y_te, yp_te, conf, rsc)
                    m.update(
                        {
                            "pair": f"{src_name}->{tgt_name}",
                            "sgroup": sgroup,
                            "n": n,
                            "rep": rep,
                            "method": mdl.name,
                            "venue": mdl.venue,
                        }
                    )
                    rows.append(m)
                except Exception as e:
                    print(
                        f"  [WARN] {mdl.name} on {src_name}->{tgt_name}: {e}",
                        flush=True,
                    )
    return f"{src_name}->{tgt_name}", rows


def run_true_refit_ablation(names, t0):
    print("\n--- [3] Ablation ---", flush=True)
    stages = [
        (
            "1. Logit stack",
            dict(
                enable_laplace=False,
                enable_dyadic=False,
                use_rep=False,
                ood_temper_scale=0.0,
                transductive=False,
            ),
        ),
        (
            "2. + Smoothing and cap",
            dict(
                enable_laplace=True,
                enable_dyadic=False,
                use_rep=False,
                ood_temper_scale=0.0,
                transductive=False,
            ),
        ),
        (
            "3. + Binning",
            dict(
                enable_laplace=True,
                enable_dyadic=True,
                use_rep=False,
                ood_temper_scale=0.0,
                transductive=False,
            ),
        ),
        (
            "4. + Features",
            dict(
                enable_laplace=True,
                enable_dyadic=True,
                use_rep=True,
                ood_temper_scale=0.0,
                transductive=False,
            ),
        ),
        (
            "5. + Individual adjustment",
            dict(
                enable_laplace=True,
                enable_dyadic=True,
                use_rep=True,
                ood_temper_scale=1.6,
                transductive=False,
            ),
        ),
        (
            "6. + Batch adjustment",
            dict(
                enable_laplace=True,
                enable_dyadic=True,
                use_rep=True,
                ood_temper_scale=1.6,
                transductive=True,
            ),
        ),
    ]
    id_list = [
        k
        for k in [
            "ConvNeXtB_IN1K_Val",
            "ResNet50_IN1K_Val",
            "CLIP_CIFAR100",
            "CLIP_Food101",
            "Qwen25_3B_MMLU_STEM",
            "Qwen25_3B_TruthfulQA",
            "SmolLM2_1.7B_MMLU_Hum",
            "Tab_Letter_MLP",
            "Tab_Satimage_HGB",
            "Tab_Waveform_HGB",
        ]
        if k in names
    ]
    sh_list = [
        (s, t)
        for s, t in [
            ("ConvNeXtB_IN1K_Val", "ConvNeXtB_IN1K_Sketch"),
            ("ResNet50_IN1K_Val", "ResNet50_IN1K_Sketch"),
            ("ConvNeXtB_IN1K_Val", "ConvNeXtB_IN1K_V2"),
            ("ResNet50_IN1K_Val", "ResNet50_IN1K_Sev5"),
            ("CLIP_CIFAR100", "CLIP_CIFAR100_C"),
            ("Qwen25_3B_MMLU_STEM", "Qwen25_3B_TruthfulQA"),
        ]
        if s in names and t in names
    ]

    ri, rs, rk = [], [], []
    dyadic_hits = 0
    dyadic_tot = 0
    for ds in id_list:
        item = _load_one(f"features/{ds}.npz")
        z, h, W, y = item["logits"], item["h"], item["W"], item["y_true"]
        yp = z.argmax(1)
        for n in [16, 64, 256]:
            if len(y) < n + 200:
                continue
            for rep in range(3):
                rng = np.random.default_rng(
                    5000 + n * 37 + rep * 13 + abs(hash(ds)) % 9999
                )
                perm = rng.permutation(len(y))
                cal = perm[:n]
                te = perm[n : min(len(y), n + 1200)]
                for sname, kw in stages:
                    m = MinimaxLOO(**kw).fit(
                        z[cal],
                        y[cal],
                        h=h[cal] if h is not None else None,
                        W=W,
                        logits_te=z[te],
                        h_te=h[te] if h is not None else None,
                    )
                    if sname.startswith("3."):
                        dyadic_tot += 1
                        dyadic_hits += int(m.dyadic_admitted_ > 0)
                    p, r = m.predict(z[te], h=h[te] if h is not None else None, W=W)
                    ev = evaluate_all(y[te], yp[te], p, r)
                    ev["stage"] = sname
                    ev["n"] = n
                    ri.append(ev)
    for s_ds, t_ds in sh_list:
        src = _load_one(f"features/{s_ds}.npz")
        tgt = _load_one(f"features/{t_ds}.npz")
        zs, hs, W, ys = src["logits"], src["h"], src["W"], src["y_true"]
        zt, ht, yt = tgt["logits"], tgt["h"], tgt["y_true"]
        ypt = zt.argmax(1)
        for n in [16, 64]:
            for rep in range(3):
                rng = np.random.default_rng(
                    8000 + n * 29 + rep * 11 + abs(hash(s_ds + t_ds)) % 9999
                )
                cal = rng.choice(len(ys), n, replace=False)
                te = rng.choice(len(yt), min(1200, len(yt)), replace=False)
                for sname, kw in stages:
                    m = MinimaxLOO(**kw).fit(
                        zs[cal],
                        ys[cal],
                        h=hs[cal] if hs is not None else None,
                        W=W,
                        logits_te=zt[te],
                        h_te=ht[te] if ht is not None else None,
                    )
                    p, r = m.predict(zt[te], h=ht[te] if ht is not None else None, W=W)
                    ev = evaluate_all(yt[te], ypt[te], p, r)
                    ev["stage"] = sname
                    rs.append(ev)
                    if "Sketch" in t_ds:
                        rk.append(ev)

    df_i, df_s, df_k = pd.DataFrame(ri), pd.DataFrame(rs), pd.DataFrame(rk)
    out = pd.DataFrame(
        {
            "ID_NLL_all": df_i.groupby("stage")["nll"].mean(),
            "ID_NLL_n16": df_i[df_i["n"] == 16].groupby("stage")["nll"].mean(),
            "ID_ECE_all": df_i.groupby("stage")["ece"].mean(),
            "Shift_NLL": df_s.groupby("stage")["nll"].mean(),
            "Shift_ECE": df_s.groupby("stage")["ece"].mean(),
            "Sketch_NLL": df_k.groupby("stage")["nll"].mean(),
            "Sketch_ECE": df_k.groupby("stage")["ece"].mean(),
        }
    )
    print(f"  Dyadic gate admitted on {dyadic_hits}/{dyadic_tot} ablation runs")
    print(out.to_string())
    out.to_csv("results/summary_component_ablation.csv")
    print(f"  Ablation finished [{time.time() - t0:.1f}s]", flush=True)


if __name__ == "__main__":
    if not os.getenv("PYTHONHASHSEED", "").isdigit():
        raise SystemExit(
            "Set PYTHONHASHSEED=0 before starting Python for repeatable splits."
        )
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    N_WORKERS = min(2, os.cpu_count() or 2)
    files = sorted(glob.glob("features/*.npz"))
    names = [os.path.basename(f).replace(".npz", "") for f in files]
    print(
        f"=== [Evaluation] {len(names)} datasets | workers={N_WORKERS} ===", flush=True
    )

    if len(names) != 56:
        raise SystemExit(
            "Expected 56 feature files. Run python -m benchmarks.extract first."
        )
    id_tasks = [
        k
        for k in names
        if not k.endswith("_C")
        and "Sev5" not in k
        and "Sketch" not in k
        and "V2" not in k
    ]
    print(
        f"\n--- [1] In-Domain Modern Benchmark ({len(id_tasks)} tasks) ---", flush=True
    )
    id_rows = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        for ds_name, rlist in ex.map(worker_id, id_tasks):
            id_rows.extend(rlist)
            print(f"  Done ID: {ds_name:32s} [{time.time() - t0:.1f}s]", flush=True)
    df_id = pd.DataFrame(id_rows)
    if df_id.shape[0] != 10800:
        raise RuntimeError("Incomplete within-task comparison")
    df_id.to_csv("results/table_modern_id_raw.csv", index=False)

    name_set = set(names)
    shift_pairs = []
    for mtag in ["ConvNeXtB", "SwinB", "ViTB16", "ResNet50"]:
        for tgt in ["IN1K_V2", "IN1K_Sev5", "IN1K_Sketch"]:
            if f"{mtag}_IN1K_Val" in name_set and f"{mtag}_{tgt}" in name_set:
                sg = (
                    "in1k_corrupt"
                    if tgt == "IN1K_Sev5"
                    else ("in1k_sketch" if tgt == "IN1K_Sketch" else "in1k_v2")
                )
                shift_pairs.append((f"{mtag}_IN1K_Val", f"{mtag}_{tgt}", sg))
    for ctag in ["CIFAR10", "CIFAR100", "OxfordPets", "Food101"]:
        if f"CLIP_{ctag}" in name_set and f"CLIP_{ctag}_C" in name_set:
            shift_pairs.append((f"CLIP_{ctag}", f"CLIP_{ctag}_C", "clip_corrupt"))
    for mtag in ["Qwen25_3B", "Qwen25_1.5B", "SmolLM2_1.7B"]:
        for src, tgt in [
            ("MMLU_STEM", "MMLU_Hum"),
            ("MMLU_Hum", "MMLU_STEM"),
            ("MMLU_STEM", "TruthfulQA"),
            ("MMLU_Hum", "TruthfulQA"),
            ("ARC_Challenge", "TruthfulQA"),
            ("MMLU_STEM", "OpenBookQA"),
        ]:
            if f"{mtag}_{src}" in name_set and f"{mtag}_{tgt}" in name_set:
                shift_pairs.append((f"{mtag}_{src}", f"{mtag}_{tgt}", "llm_shift"))

    print(
        f"\n--- [2] Real Distribution Shift Benchmark ({len(shift_pairs)} pairs) ---",
        flush=True,
    )
    sh_rows = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as ex:
        for pname, rlist in ex.map(worker_shift, shift_pairs):
            sh_rows.extend(rlist)
            print(f"  Done Shift: {pname} [{time.time() - t0:.1f}s]", flush=True)
    df_sh = pd.DataFrame(sh_rows)
    if df_sh.shape[0] != 8976:
        raise RuntimeError("Incomplete transfer comparison")
    df_sh.to_csv("results/table_modern_shift_raw.csv", index=False)

    print("\n================ [SUMMARY A] MODERN ID: ALL BUDGETS ================")
    s_all = (
        df_id.groupby(["method", "venue"])[
            ["nll", "brier", "ece", "smce", "aurc", "hcer90", "auroc"]
        ]
        .mean()
        .sort_values("nll")
    )
    print(s_all.to_string())
    s_all.to_csv("results/summary_id_all.csv")

    print("\n================ [SUMMARY B] MODERN ID: SCARCE (n<=64) ================")
    s_sc = (
        df_id[df_id["n"] <= 64]
        .groupby(["method", "venue"])[
            ["nll", "brier", "ece", "smce", "aurc", "hcer90", "auroc"]
        ]
        .mean()
        .sort_values("nll")
    )
    print(s_sc.to_string())
    s_sc.to_csv("results/summary_id_scarce.csv")

    print(
        "\n================ [SUMMARY C] MODERN ID NLL BY BUDGET (BY TASK) ================"
    )
    s_nb = df_id.pivot_table(
        index=["method", "venue"], columns="n", values="nll", aggfunc="mean"
    )
    s_nb["mean"] = s_nb.mean(axis=1)
    s_nb = s_nb.sort_values("mean")
    print(s_nb.to_string())
    s_nb.to_csv("results/summary_id_nll_by_budget.csv")

    for mod in sorted(df_id["modality"].unique()):
        sm = (
            df_id[df_id["modality"] == mod]
            .groupby(["method", "venue"])[
                ["nll", "brier", "ece", "aurc", "hcer90", "auroc"]
            ]
            .mean()
            .sort_values("nll")
        )
        sm.to_csv(f"results/summary_id_{mod}.csv")

    print(
        "\n================ [SUMMARY E] DISTRIBUTION SHIFT (ALL 34 PAIRS) ================"
    )
    pe = df_sh.groupby(["method", "venue", "pair"])["ece"].mean().reset_index()
    we = pe.groupby(["method", "venue"])["ece"].max().rename("w_ece")
    s_sh = df_sh.groupby(["method", "venue"])[
        ["nll", "brier", "ece", "smce", "aurc", "hcer90", "auroc"]
    ].mean()
    s_sh["w_ece"] = we
    s_sh = s_sh.sort_values("nll")
    print(s_sh.to_string())
    s_sh.to_csv("results/summary_shift_all.csv")

    for sg in sorted(df_sh["sgroup"].unique()):
        sub = df_sh[df_sh["sgroup"] == sg]
        pe_s = sub.groupby(["method", "venue", "pair"])["ece"].mean().reset_index()
        we_s = pe_s.groupby(["method", "venue"])["ece"].max().rename("w_ece")
        ss = sub.groupby(["method", "venue"])[
            ["nll", "brier", "ece", "hcer90", "auroc"]
        ].mean()
        ss["w_ece"] = we_s
        ss.sort_values("nll").to_csv(f"results/summary_shift_{sg}.csv")

    print(
        "\n================ [SUMMARY F] DATASET-CLUSTERED 95% BOOTSTRAP CIs ================"
    )
    ds_m = (
        df_id.groupby(["method", "venue", "dataset"])[["nll", "auroc"]]
        .mean()
        .reset_index()
    )
    ours_ds = ds_m[ds_m["method"] == "MinimaxLOO"].set_index("dataset")
    rng_b = np.random.default_rng(42)
    ci_rows = []
    for meth, ven in s_all.index:
        if meth == "MinimaxLOO":
            continue
        base = ds_m[ds_m["method"] == meth].set_index("dataset")
        cm = ours_ds.index.intersection(base.index)
        diff = (ours_ds.loc[cm, "nll"] - base.loc[cm, "nll"]).values
        rel = -100.0 * float(np.mean(diff) / np.mean(base.loc[cm, "nll"].values))
        win_ds = int(np.sum(diff < 0))
        boots = [
            float(np.mean(diff[rng_b.integers(0, len(diff), len(diff))]))
            for _ in range(2000)
        ]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        auc_g = 100.0 * float(
            np.mean(ours_ds.loc[cm, "auroc"].values - base.loc[cm, "auroc"].values)
        )
        ci_rows.append(
            {
                "baseline": meth,
                "venue": ven,
                "rel_nll_gain_pct": rel,
                "ds_wins": f"{win_ds}/{len(cm)}",
                "ci_lo": lo,
                "ci_hi": hi,
                "auroc_gain_pp": auc_g,
            }
        )
    df_ci = pd.DataFrame(ci_rows).sort_values("rel_nll_gain_pct")
    print(df_ci.to_string(index=False))
    df_ci.to_csv("results/summary_paired_bootstrap_ci.csv", index=False)

    run_true_refit_ablation(name_set, t0)
    print(
        f"\n=== [Evaluation COMPLETE] Total time: {(time.time() - t0) / 60:.2f} min ===",
        flush=True,
    )
