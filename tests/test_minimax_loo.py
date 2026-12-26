import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
import sys, os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import minimax_loo as ml


def test_newton_loo_sign_and_accuracy():
    rng = np.random.default_rng(7)
    n, d, lam = 40, 4, 4.0
    X = rng.normal(0, 1, (n, d))
    base = rng.normal(0, 1, n)
    y = (rng.uniform(0, 1, n) < expit(base + 0.5 * X[:, 0] - 0.4 * X[:, 1])).astype(
        float
    )
    mu = X.mean(0)
    sd = np.maximum(X.std(0), 1e-4)
    Xs = np.clip((X - mu) / sd, -5, 5)

    def solve(Xi, bi, yi):
        def lg(w):
            z = np.clip(bi + Xi @ w, -20, 20)
            p = expit(z)
            nll = -np.sum(
                yi * np.log(np.clip(p, 1e-12, 1))
                + (1 - yi) * np.log(np.clip(1 - p, 1e-12, 1))
            )
            return float(nll + 0.5 * lam * np.sum(w * w)), Xi.T @ (p - yi) + lam * w

        return minimize(lg, np.zeros(d), jac=True, method="BFGS").x

    w_full = solve(Xs, base, y)
    z_full = base + Xs @ w_full
    z_exact = np.array(
        [
            base[i]
            + Xs[i]
            @ solve(
                Xs[np.arange(n) != i], base[np.arange(n) != i], y[np.arange(n) != i]
            )
            for i in range(n)
        ]
    )
    p_full = expit(z_full)
    W = np.maximum(p_full * (1 - p_full), 1e-6)
    H_inv = np.linalg.inv(Xs.T @ (W[:, None] * Xs) + lam * np.eye(d))
    h = np.sum((Xs @ H_inv) * Xs, 1)
    z_newton = z_full + (p_full - y) * h / np.maximum(1 - W * h, 0.15)
    corr = float(np.corrcoef(z_exact - z_full, z_newton - z_full)[0, 1])
    assert corr > 0.999, f"Newton LOO correlation too low: {corr}"


def test_minimax_loo_end_to_end():
    rng = np.random.default_rng(42)
    for C in [4, 10, 100]:
        d = 32
        W = rng.normal(0, 1, (C, d))
        hc = rng.normal(0, 1, (32, d))
        zc = hc @ W.T
        yc = np.argmax(zc + rng.normal(0, 1.2, zc.shape), 1)
        ht = rng.normal(0, 1.3, (128, d))
        zt = ht @ W.T
        for trans in [False, True]:
            for rep in [False, True]:
                cal = ml.MinimaxLOO(transductive=trans, use_rep=rep).fit(
                    zc, yc, h=hc if rep else None, W=W if rep else None
                )
                p, r = cal.predict(zt, h=ht if rep else None, W=W if rep else None)
                assert p.shape == (128,) and np.all(np.isfinite(p))
                assert p.min() >= 0.0 and p.max() <= 1.0 - 1.0 / (32 * C + 2.0) + 1e-6


if __name__ == "__main__":
    test_newton_loo_sign_and_accuracy()
    test_minimax_loo_end_to_end()
    print("ALL UNIT TESTS PASSED!")
