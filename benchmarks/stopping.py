import time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from minimax_loo import MinimaxLOO
from benchmarks.baselines import TempScaling


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(1)

    X, y = load_digits(return_X_y=True)
    X = X.reshape(-1, 1, 8, 8).astype(np.float32) / 16.0
    X_tr, X_rest, y_tr, y_rest = train_test_split(
        X, y, test_size=0.45, random_state=42, stratify=y
    )
    X_cal, X_te, y_cal, y_te = train_test_split(
        X_rest, y_rest, test_size=0.72, random_state=42, stratify=y_rest
    )
    X_tr_t = torch.tensor(X_tr)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_cal_t = torch.tensor(X_cal)
    X_te_t = torch.tensor(X_te)

    class SmallConvNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(1, 64, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(2),
                nn.Flatten(),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Linear(128, 10),
            )

        def forward(self, x):
            return self.net(x)

    K = 20
    models = []
    for k in range(K):
        torch.manual_seed(200 + k)
        m = SmallConvNet()
        opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
        idx = torch.randint(0, len(X_tr_t), (len(X_tr_t),))
        for _ in range(18):
            for b0 in range(0, len(idx), 128):
                bi = idx[b0 : b0 + 128]
                opt.zero_grad()
                F.cross_entropy(m(X_tr_t[bi]), y_tr_t[bi]).backward()
                opt.step()
        m.eval()
        models.append(m)

    with torch.no_grad():
        cal_z = np.stack([m(X_cal_t).numpy() for m in models], axis=0)

    full_cal_acc = float(np.mean(cal_z.mean(0).argmax(1) == y_cal))
    ts = TempScaling().fit(cal_z[0], y_cal)
    ml = MinimaxLOO(transductive=False, use_rep=False).fit(cal_z[0], y_cal)

    def score_mp(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).max(axis=1)

    def score_ts(z):
        zt = z / ts.T
        e = np.exp(zt - zt.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True)).max(axis=1)

    def score_ent(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        return 1.0 + np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1) / np.log(10.0)

    def score_ml(z):
        p, _ = ml.predict(z)
        return p

    def select_tau(fn, target_drop=0.005):
        cal_cum = np.cumsum(cal_z, axis=0) / np.arange(1, K + 1)[:, None, None]
        scs = np.stack([fn(cal_cum[t]) for t in range(K)], axis=0)
        best_tau, best_p = 0.999, float(K)
        for tau in np.linspace(0.50, 0.998, 100):
            hit = scs >= tau
            first = np.where(hit.any(0), np.argmax(hit, 0), K - 1)
            acc = float(
                np.mean(
                    [
                        cal_cum[first[i], i].argmax() == y_cal[i]
                        for i in range(len(y_cal))
                    ]
                )
            )
            ap = float(np.mean(first + 1))
            if acc >= full_cal_acc - target_drop and ap < best_p:
                best_p = ap
                best_tau = float(tau)
        return best_tau

    tau_mp = select_tau(score_mp)
    tau_ts = select_tau(score_ts)
    tau_ent = select_tau(score_ent)
    tau_ml = select_tau(score_ml)

    N_te = len(X_te_t)

    def bench_static():
        t0 = time.perf_counter()
        corr = 0
        with torch.no_grad():
            for i in range(N_te):
                xi = X_te_t[i : i + 1]
                az = models[0](xi)
                for k in range(1, K):
                    az = az + models[k](xi)
                if int(az.argmax(1).item()) == int(y_te[i]):
                    corr += 1
        dt = time.perf_counter() - t0
        return {
            "ms": 1000 * dt / N_te,
            "sps": N_te / dt,
            "acc": corr / N_te,
            "passes": float(K),
        }

    def bench_dyn(fn, tau):
        t0 = time.perf_counter()
        corr = 0
        tot_p = 0
        with torch.no_grad():
            for i in range(N_te):
                xi = X_te_t[i : i + 1]
                az = None
                for k in range(K):
                    zk = models[k](xi)
                    az = zk if az is None else (az + zk)
                    if float(fn((az / (k + 1)).numpy())[0]) >= tau:
                        tot_p += k + 1
                        break
                else:
                    tot_p += K
                if int(az.argmax(1).item()) == int(y_te[i]):
                    corr += 1
        dt = time.perf_counter() - t0
        return {
            "ms": 1000 * dt / N_te,
            "sps": N_te / dt,
            "acc": corr / N_te,
            "passes": tot_p / N_te,
        }

    s_st = bench_static()
    s_mp = bench_dyn(score_mp, tau_mp)
    s_ts = bench_dyn(score_ts, tau_ts)
    s_en = bench_dyn(score_ent, tau_ent)
    s_ml = bench_dyn(score_ml, tau_ml)

    out = {
        "K": K,
        "n_test": N_te,
        "Static": s_st,
        "MaxProb": s_mp,
        "TempScaled": s_ts,
        "Entropy": s_en,
        "MinimaxLOO": s_ml,
        "speedup": {
            k: s_st["ms"] / v["ms"]
            for k, v in [
                ("MaxProb", s_mp),
                ("TempScaled", s_ts),
                ("Entropy", s_en),
                ("MinimaxLOO", s_ml),
            ]
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
