import math
import numpy as np
from scipy.special import softmax, expit, logsumexp
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression


def _safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _soft_ece_np(y, p, n_bins=12, sigma=0.07):
    centers = (np.arange(n_bins) + 0.5) / n_bins
    diff = (p[:, None] - centers[None, :]) / sigma
    w = np.exp(-0.5 * diff * diff)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    masses = np.maximum(w.sum(axis=0), 1e-12)
    b_conf = (w * p[:, None]).sum(axis=0) / masses
    b_acc = (w * y[:, None]).sum(axis=0) / masses
    gaps = b_conf - b_acc
    return float(np.sum((masses / len(y)) * np.sqrt(gaps * gaps + 1e-6)))


def _extract_logit_features(logits):
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits, axis=1)
    C = logits.shape[1]
    p_sorted = np.sort(probs, axis=1)
    z_sorted = np.sort(logits, axis=1)
    top1 = p_sorted[:, -1]
    top2 = p_sorted[:, -2]
    margin = np.clip(z_sorted[:, -1] - z_sorted[:, -2], -20.0, 20.0)
    logmargin = np.log1p(np.maximum(margin, 0.0))
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    negent = 1.0 - ent / max(math.log(C), 1e-6)
    pmargin = top1 - top2
    z_std = np.clip(np.std(logits, axis=1), 0.0, 20.0)
    energy_gap = np.clip(z_sorted[:, -1] - logsumexp(logits, axis=1), -20.0, 0.0)
    return probs, top1, margin, logmargin, negent, pmargin, z_std, energy_gap


def _fit_reg_ts_loo(logits, y_true, prior_var=2.25):
    y_true = np.asarray(y_true, dtype=np.int64)
    n, C = logits.shape
    rows = np.arange(n)
    corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)

    def obj_grad(u_arr):
        u = float(np.clip(u_arr[0], -3.0, 3.5))
        inv_T = math.exp(-u)
        p = softmax(logits * inv_T, axis=1)
        nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
        ez = np.sum(p * logits, axis=1)
        g_u = -inv_T * np.sum(ez - logits[rows, y_true]) + u / prior_var
        return float(nll + 0.5 * (u * u) / prior_var), np.array([g_u])

    res = minimize(obj_grad, [0.0], jac=True, method="BFGS", options={"maxiter": 40})
    u = float(np.clip(res.x[0], -3.0, 3.5))
    inv_T = math.exp(-u)
    p = softmax(logits * inv_T, axis=1)
    ez = np.sum(p * logits, axis=1)
    var_z = np.maximum(np.sum(p * (logits**2), axis=1) - ez**2, 0.0)
    g_i = -inv_T * (ez - logits[rows, y_true])
    H = max(float(np.sum((inv_T**2) * var_z) + 1.0 / prior_var), 1.0)
    u_loo = np.clip(u + g_i / H, -3.0, 3.5)
    top1_loo = np.clip(
        np.max(softmax(logits * np.exp(-u_loo)[:, None], axis=1), axis=1),
        1e-6,
        1.0 - 1e-6,
    )
    loo_nll = float(
        -np.mean(corr * np.log(top1_loo) + (1.0 - corr) * np.log(1.0 - top1_loo))
    )
    return {"T": math.exp(u), "p_loo": top1_loo, "loo_nll": loo_nll}


def _fit_ets_loo(logits, y_true, base_T):
    y_true = np.asarray(y_true, dtype=np.int64)
    n, C = logits.shape
    corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
    p_t = softmax(logits / base_T, axis=1)
    p_1 = softmax(logits, axis=1)
    p_u = np.full_like(p_1, 1.0 / C)

    def fit_w(pt, p1, pu, ys):
        rs = np.arange(len(ys))

        def obj(u):
            w = softmax(u)
            pm = w[0] * pt + w[1] * p1 + w[2] * pu
            return float(
                -np.mean(np.log(np.clip(pm[rs, ys], 1e-12, 1.0))) + 0.02 * np.sum(u * u)
            )

        res = minimize(
            obj, [1.5, -0.5, -2.0], method="Nelder-Mead", options={"maxiter": 80}
        )
        return softmax(res.x)

    w_full = fit_w(p_t, p_1, p_u, y_true)
    K = 4
    idx = np.arange(n)
    p_oof = np.zeros(n)
    for k in range(K):
        va = idx % K == k
        wk = fit_w(p_t[~va], p_1[~va], p_u[~va], y_true[~va])
        p_oof[va] = np.max(wk[0] * p_t[va] + wk[1] * p_1[va] + wk[2] * p_u[va], axis=1)
    p_oof = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
    loo_nll = float(-np.mean(corr * np.log(p_oof) + (1.0 - corr) * np.log(1.0 - p_oof)))
    return {"w": w_full, "base_T": base_T, "p_loo": p_oof, "loo_nll": loo_nll}


def _fit_adaptive_temp_loo(logits, y_true, Z_mod, lam_b=2.0):
    """Approximate deletion for a log-linear temperature."""
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    rows = np.arange(n)
    corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
    Z_mod = np.atleast_2d(Z_mod)
    if Z_mod.shape[0] != n:
        Z_mod = Z_mod.T
    d = Z_mod.shape[1]
    mu = Z_mod.mean(axis=0)
    sd = np.maximum(Z_mod.std(axis=0), 1e-4)
    Zs = np.clip((Z_mod - mu) / sd, -4.0, 4.0)
    X = np.column_stack([np.ones(n), Zs])
    reg = np.array([1.0 / 2.25] + [lam_b] * d, dtype=np.float64)

    def obj_grad(theta):
        u = np.clip(X @ theta, -3.0, 3.5)
        inv_T = np.exp(-u)
        p = softmax(logits * inv_T[:, None], axis=1)
        nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
        ez = np.sum(p * logits, axis=1)
        g_u = -inv_T * (ez - logits[rows, y_true])
        g = X.T @ g_u + reg * theta
        return float(nll + 0.5 * np.sum(reg * theta * theta)), g

    res = minimize(
        obj_grad, np.zeros(d + 1), jac=True, method="BFGS", options={"maxiter": 40}
    )
    theta = res.x
    u = np.clip(X @ theta, -3.0, 3.5)
    inv_T = np.exp(-u)
    p = softmax(logits * inv_T[:, None], axis=1)
    ez = np.sum(p * logits, axis=1)
    var_z = np.maximum(np.sum(p * (logits**2), axis=1) - ez**2, 0.0)
    g_u = -inv_T * (ez - logits[rows, y_true])
    H = X.T @ (((inv_T**2) * var_z)[:, None] * X) + np.diag(reg)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H)
    dtheta = (g_u[:, None] * X) @ H_inv
    u_loo = np.clip(u + np.sum(dtheta * X, axis=1), -3.0, 3.5)
    top1_loo = np.clip(
        np.max(softmax(logits * np.exp(-u_loo)[:, None], axis=1), axis=1),
        1e-6,
        1.0 - 1e-6,
    )
    loo_nll = float(
        -np.mean(corr * np.log(top1_loo) + (1.0 - corr) * np.log(1.0 - top1_loo))
    )
    return {"theta": theta, "mu": mu, "sd": sd, "p_loo": top1_loo, "loo_nll": loo_nll}


def _fit_fast_vector_scaling_loo(logits, y_true, base_T, lam=1.0):
    y_true = np.asarray(y_true, dtype=np.int64)
    n, C = logits.shape
    if C > 30:
        return None
    z0 = logits / base_T
    rows = np.arange(n)
    top1_idx = np.argmax(logits, axis=1)
    corr = (top1_idx == y_true).astype(np.float64)
    Y_oh = np.zeros((n, C), dtype=np.float64)
    Y_oh[rows, y_true] = 1.0

    def obj_grad(theta):
        d = theta[:C]
        b = theta[C:]
        zc = z0 * (1.0 + d[None, :]) + b[None, :]
        p = softmax(zc, axis=1)
        nll = -np.sum(Y_oh * np.log(np.clip(p, 1e-12, 1.0)))
        diff = p - Y_oh
        gd = np.sum(diff * z0, axis=0) + lam * d
        gb = np.sum(diff, axis=0) + lam * b
        return float(nll + 0.5 * lam * (np.sum(d * d) + np.sum(b * b))), np.concatenate(
            [gd, gb]
        )

    res = minimize(
        obj_grad, np.zeros(2 * C), jac=True, method="L-BFGS-B", options={"maxiter": 35}
    )
    d, b = res.x[:C], res.x[C:]
    zc = z0 * (1.0 + d[None, :]) + b[None, :]
    p = softmax(zc, axis=1)
    diff = p - Y_oh
    w = np.maximum(p * (1.0 - p), 1e-6)
    g_d = diff * z0
    g_b = diff
    H_d = np.sum(w * (z0**2), axis=0) + lam
    H_b = np.sum(w, axis=0) + lam
    d_loo = d[None, :] + g_d / H_d[None, :]
    b_loo = b[None, :] + g_b / H_b[None, :]
    p_loo_all = softmax(z0 * (1.0 + d_loo) + b_loo, axis=1)
    p_loo = np.clip(p_loo_all[rows, top1_idx], 1e-6, 1.0 - 1e-6)
    loo_nll = float(-np.mean(corr * np.log(p_loo) + (1.0 - corr) * np.log(1.0 - p_loo)))
    return {"d": d, "b": b, "base_T": base_T, "p_loo": p_loo, "loo_nll": loo_nll}


def _fit_odir_full_loo(logits, y_true, base_T, lam_off=10.0, lam_diag=2.0):
    y_true = np.asarray(y_true, dtype=np.int64)
    n, C = logits.shape
    if C > 12 or n < 3 * C:
        return None
    z0 = logits / base_T
    rows = np.arange(n)
    top1_idx = np.argmax(logits, axis=1)
    corr = (top1_idx == y_true).astype(np.float64)
    Y_oh = np.zeros((n, C), dtype=np.float64)
    Y_oh[rows, y_true] = 1.0
    reg_W = np.full((C, C), lam_off, dtype=np.float64)
    np.fill_diagonal(reg_W, lam_diag)

    def solve_wb(z_in, Y_in):
        def obj_grad(theta):
            dW = theta[: C * C].reshape(C, C)
            b = theta[C * C :]
            p = softmax(z_in @ (np.eye(C) + dW) + b[None, :], axis=1)
            nll = -np.sum(Y_in * np.log(np.clip(p, 1e-12, 1.0)))
            diff = p - Y_in
            gW = z_in.T @ diff + reg_W * dW
            gb = np.sum(diff, axis=0) + lam_diag * b
            return float(
                nll + 0.5 * np.sum(reg_W * dW * dW) + 0.5 * lam_diag * np.sum(b * b)
            ), np.concatenate([gW.ravel(), gb])

        res = minimize(
            obj_grad,
            np.zeros(C * C + C),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 40},
        )
        return res.x[: C * C].reshape(C, C), res.x[C * C :]

    dW, b = solve_wb(z0, Y_oh)
    K = 5
    idx = np.arange(n)
    p_oof = np.zeros(n)
    for k in range(K):
        va = idx % K == k
        dWk, bk = solve_wb(z0[~va], Y_oh[~va])
        pk = softmax(z0[va] @ (np.eye(C) + dWk) + bk[None, :], axis=1)
        p_oof[va] = pk[np.arange(va.sum()), top1_idx[va]]
    p_oof = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
    loo_nll = float(-np.mean(corr * np.log(p_oof) + (1.0 - corr) * np.log(1.0 - p_oof)))
    return {"dW": dW, "b": b, "base_T": base_T, "p_loo": p_oof, "loo_nll": loo_nll}


def _fit_residual_bayes_loo(X, base_logit, y, lam=8.0):
    n, d = X.shape
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-4)
    Xs = np.clip((X - mu) / sd, -5.0, 5.0)

    def loss_grad(w):
        z = np.clip(base_logit + Xs @ w, -20.0, 20.0)
        p = expit(z)
        nll = -np.sum(
            y * np.log(np.clip(p, 1e-12, 1.0))
            + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0))
        )
        return float(nll + 0.5 * lam * np.sum(w * w)), Xs.T @ (p - y) + lam * w

    res = minimize(
        loss_grad, np.zeros(d), jac=True, method="BFGS", options={"maxiter": 40}
    )
    w = res.x
    z = np.clip(base_logit + Xs @ w, -20.0, 20.0)
    p = expit(z)
    W = np.maximum(p * (1.0 - p), 1e-6)
    H = Xs.T @ (W[:, None] * Xs) + lam * np.eye(d)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        H_inv = np.linalg.pinv(H)
    h = np.sum((Xs @ H_inv) * Xs, axis=1)
    denom = np.maximum(1.0 - W * h, 0.15)
    z_loo = z + (p - y) * h / denom
    var_loo = np.maximum(h / denom, 0.0)
    p_loo = np.clip(
        expit(z_loo / np.sqrt(1.0 + (math.pi / 8.0) * var_loo)), 1e-6, 1.0 - 1e-6
    )
    loo_nll = float(-np.mean(y * np.log(p_loo) + (1.0 - y) * np.log(1.0 - p_loo)))
    return {
        "mu": mu,
        "sd": sd,
        "w": w,
        "H_inv": H_inv,
        "p_loo": p_loo,
        "loo_nll": loo_nll,
    }


def _predict_residual_bayes(model, X, base_logit):
    Xs = np.clip((X - model["mu"]) / model["sd"], -5.0, 5.0)
    z = np.clip(base_logit + Xs @ model["w"], -20.0, 20.0)
    var = np.maximum(np.sum((Xs @ model["H_inv"]) * Xs, axis=1), 0.0)
    p_mean = np.clip(expit(z / np.sqrt(1.0 + (math.pi / 8.0) * var)), 1e-6, 1.0 - 1e-6)
    return p_mean, p_mean * (1.0 - p_mean) * np.sqrt(var)


_SVD_CACHE = {}


class MinimaxLOO:
    """Estimate correctness probability and a separate score for ranking predictions."""

    def __init__(
        self,
        transductive=False,
        use_rep=True,
        ood_temper_scale=1.6,
        enable_laplace=True,
        enable_dyadic=True,
    ):
        self.transductive = transductive
        self.use_rep = use_rep
        self.ood_temper_scale = ood_temper_scale
        self.enable_laplace = enable_laplace
        self.enable_dyadic = enable_dyadic
        self.name = (
            "MinimaxLOO-Batch"
            if transductive
            else ("MinimaxLOO" if use_rep else "MinimaxLOO (logit)")
        )
        self.venue = "Ours"
        self.dyadic_admitted_ = 0
        self.rep_admitted_ = 0

    def _fit_rep_projector(self, h, W):
        h = np.asarray(h, dtype=np.float64)
        self.h_dim = h.shape[1]
        if W is not None and W.shape[1] == h.shape[1]:
            W64 = np.asarray(W, dtype=np.float64)
            key = (
                W64.shape,
                float(W64.flat[0]),
                float(W64.flat[-1]),
                float(np.sum(W64)),
            )
            if key not in _SVD_CACHE:
                if len(_SVD_CACHE) >= 32:
                    _SVD_CACHE.clear()
                _, S, Vt = np.linalg.svd(W64, full_matrices=False)
                r = max(1, int(np.sum(S > 1e-5 * S[0])))
                Vr = Vt[:r]
                W_norm = W64 / np.maximum(
                    np.linalg.norm(W64, axis=1, keepdims=True), 1e-8
                )
                _SVD_CACHE[key] = (Vr, W_norm)
            self._Vr, self._W_norm = _SVD_CACHE[key]
        else:
            self._Vr = None
            self._W_norm = None
        hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
        self._hn_cal = hn
        self._k_nn = min(5, max(2, len(h) // 8))

    def _extract_rep_invariants(self, h, is_cal=False):
        """Summarize the embedding and its neighbors."""
        h = np.asarray(h, dtype=np.float64)
        norms = np.linalg.norm(h, axis=1)
        hn = h / np.maximum(norms[:, None], 1e-8)
        log_norm = np.log1p(norms)
        if self._Vr is not None:
            h_par = (hn @ self._Vr.T) @ self._Vr
            null_frac = np.linalg.norm(hn - h_par, axis=1)
            cos_sim = hn @ self._W_norm.T
            cs = np.sort(cos_sim, axis=1)
            cos_margin = cs[:, -1] - cs[:, -2]
        else:
            null_frac = np.zeros(len(h))
            cos_margin = np.zeros(len(h))
        if is_cal:
            sim = hn @ self._hn_cal.T
            np.fill_diagonal(sim, -2.0)
            knn_sim = np.mean(np.sort(sim, axis=1)[:, -self._k_nn :], axis=1)
        else:
            sim = hn @ self._hn_cal.T
            knn_sim = np.mean(np.sort(sim, axis=1)[:, -self._k_nn :], axis=1)
        return np.column_stack([null_frac, log_norm, cos_margin, knn_sim])

    def fit(self, logits, y_true, h=None, W=None, b=None, logits_te=None, h_te=None):
        logits = np.asarray(logits, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        if (
            n < 4
            or C < 2
            or y_true.shape != (n,)
            or np.any((y_true < 0) | (y_true >= C))
        ):
            raise ValueError("Expected at least four rows and labels in [0, C).")
        self.C = C
        self.n_cal = n
        self.has_rep = self.use_rep and h is not None
        y_pred = np.argmax(logits, axis=1)
        y = (y_pred == y_true).astype(np.float64)
        probs, top1, margin, logmargin, negent, pmargin, z_std, energy_gap = (
            _extract_logit_features(logits)
        )

        R_cal = None
        if self.has_rep:
            self._fit_rep_projector(h, W)
            R_cal = self._extract_rep_invariants(h, is_cal=True)

        candidates = []

        ts = _fit_reg_ts_loo(logits, y_true, prior_var=2.25)
        self.ts_T = ts["T"]
        candidates.append(
            {
                "kind": "ts",
                "model": ts,
                "p_loo": ts["p_loo"],
                "loo_nll": ts["loo_nll"],
                "prior_w": 0.28 if (n <= 32 or C > 25) else 0.16,
            }
        )

        if self.enable_laplace:
            p_ts_lap_loo = np.clip(
                ((n - 1.0) * ts["p_loo"] + 1.0) / (n + 1.0), 1e-6, 1.0 - 1e-6
            )
            lap_loo_nll = float(
                -np.mean(
                    y * np.log(p_ts_lap_loo) + (1.0 - y) * np.log(1.0 - p_ts_lap_loo)
                )
            )
            candidates.append(
                {
                    "kind": "ts_lap",
                    "model": ts,
                    "p_loo": p_ts_lap_loo,
                    "loo_nll": lap_loo_nll,
                    "prior_w": 0.08,
                }
            )

        ets = _fit_ets_loo(logits, y_true, ts["T"])
        candidates.append(
            {
                "kind": "ets",
                "model": ets,
                "p_loo": ets["p_loo"],
                "loo_nll": ets["loo_nll"],
                "prior_w": 0.22 if (n <= 32 or C > 25) else 0.18,
            }
        )

        p_ts_cal = np.max(softmax(logits / ts["T"], axis=1), axis=1)
        l_ts_cal = _safe_logit(p_ts_cal)

        lam_m = max(1.5, 96.0 / max(n, 16))
        mts = _fit_adaptive_temp_loo(logits, y_true, margin[:, None], lam_b=lam_m)
        candidates.append(
            {
                "kind": "mts",
                "model": mts,
                "p_loo": mts["p_loo"],
                "loo_nll": mts["loo_nll"],
                "prior_w": 0.14,
            }
        )

        for lam_v, pw in [(0.5, 0.12 if n >= 64 else 0.04), (3.0, 0.12), (14.0, 0.12)]:
            vs = _fit_fast_vector_scaling_loo(logits, y_true, ts["T"], lam=lam_v)
            if vs is not None:
                candidates.append(
                    {
                        "kind": "sdir",
                        "model": vs,
                        "p_loo": vs["p_loo"],
                        "loo_nll": vs["loo_nll"],
                        "prior_w": pw,
                    }
                )

        od = _fit_odir_full_loo(logits, y_true, ts["T"], lam_off=10.0, lam_diag=2.0)
        if od is not None:
            candidates.append(
                {
                    "kind": "odir",
                    "model": od,
                    "p_loo": od["p_loo"],
                    "loo_nll": od["loo_nll"],
                    "prior_w": 0.12,
                }
            )

        X_res = np.column_stack([margin, logmargin, negent, pmargin, z_std, energy_gap])
        lam_res = max(3.0, 320.0 / max(n, 16))
        if C > 25:
            lam_res = max(lam_res, 12.0)
        rb = _fit_residual_bayes_loo(X_res, l_ts_cal, y, lam=lam_res)
        candidates.append(
            {
                "kind": "res_logit",
                "model": rb,
                "p_loo": rb["p_loo"],
                "loo_nll": rb["loo_nll"],
                "prior_w": 0.08 if (n <= 32 or C > 25) else 0.14,
            }
        )

        best_logit_nll = min(c["loo_nll"] for c in candidates)
        self.rep_admitted_ = 0
        if self.has_rep and R_cal is not None:
            lam_mr = max(2.0, 128.0 / max(n, 16))
            mts_r = _fit_adaptive_temp_loo(
                logits,
                y_true,
                np.column_stack([margin, R_cal[:, 0], R_cal[:, 1]]),
                lam_b=lam_mr,
            )
            if mts_r["loo_nll"] + 1.0 / n < best_logit_nll:
                self.rep_admitted_ += 1
                candidates.append(
                    {
                        "kind": "mts_rep",
                        "model": mts_r,
                        "p_loo": mts_r["p_loo"],
                        "loo_nll": mts_r["loo_nll"],
                        "prior_w": 0.12,
                    }
                )
            X_rep = np.column_stack([margin, negent, pmargin, R_cal])
            lam_rep = max(4.0, 480.0 / max(n, 16))
            rb_rep = _fit_residual_bayes_loo(X_rep, l_ts_cal, y, lam=lam_rep)
            if rb_rep["loo_nll"] + 2.0 / n < best_logit_nll:
                self.rep_admitted_ += 1
                candidates.append(
                    {
                        "kind": "res_rep",
                        "model": rb_rep,
                        "p_loo": rb_rep["p_loo"],
                        "loo_nll": rb_rep["loo_nll"],
                        "prior_w": 0.14,
                    }
                )

        best_r1 = min(candidates, key=lambda c: c["loo_nll"])
        self.anchor = best_r1
        best_r1_nll = best_r1["loo_nll"]
        p0_cal = best_r1["p_loo"]
        s_cal = _safe_logit(p0_cal)
        log_log_n = math.log(max(math.log(max(n, 3)), 1.05))
        admitted = 0

        def _fit_dyadic_map(sc_in, y_in, p0_in, K_in):
            edges = np.quantile(sc_in, np.linspace(0.0, 1.0, K_in + 1))
            edges[0] = -np.inf
            edges[-1] = np.inf
            edges = np.unique(edges)
            nB = len(edges) - 1
            if nB < 2:
                return None
            bidx = np.clip(np.searchsorted(edges, sc_in, side="right") - 1, 0, nB - 1)
            bc, bv, bn = np.zeros(nB), np.zeros(nB), np.zeros(nB)
            for b_i in range(nB):
                m = bidx == b_i
                nb = int(np.sum(m))
                if nb == 0:
                    continue
                bn[b_i] = nb
                bc[b_i] = float(np.median(sc_in[m]))
                bv[b_i] = (float(np.sum(y_in[m])) + 2.0 * float(np.mean(p0_in[m]))) / (
                    nb + 2.0
                )
            valid = bn > 0
            if np.sum(valid) < 2:
                return None
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            bv_mono = iso.fit_transform(bc[valid], bv[valid], sample_weight=bn[valid])
            return bc[valid], bv_mono, bn[valid]

        idx_arr = np.arange(n)
        for K in [4, 8, 16] if self.enable_dyadic else []:
            if n < 8 * K:
                continue
            full_map = _fit_dyadic_map(s_cal, y, p0_cal, K)
            if full_map is None:
                continue
            bc_f, bv_f, bn_f = full_map
            p_oof = np.zeros(n)
            for kf in range(4):
                va = idx_arr % 4 == kf
                fmap = _fit_dyadic_map(s_cal[~va], y[~va], p0_cal[~va], K)
                if fmap is None:
                    p_oof[va] = p0_cal[va]
                else:
                    p_oof[va] = np.interp(s_cal[va], fmap[0], fmap[1])
            p_oof = np.clip(p_oof, 1e-6, 1.0 - 1e-6)
            loo_nll_k = float(
                -np.mean(y * np.log(p_oof) + (1.0 - y) * np.log(1.0 - p_oof))
            )
            pen_thm1 = float(np.sum((bn_f / n) * np.log1p(1.0 / bn_f)))
            pen_thm3 = ((len(bn_f) - 1) * log_log_n) / n
            if loo_nll_k + pen_thm1 + pen_thm3 < best_r1_nll:
                admitted += 1
                candidates.append(
                    {
                        "kind": "dyadic_part",
                        "centers": bc_f,
                        "vals": bv_f,
                        "counts": bn_f,
                        "p_loo": p_oof,
                        "loo_nll": loo_nll_k,
                        "prior_w": 0.12,
                    }
                )
        self.dyadic_admitted_ = admitted

        P_loo = np.column_stack([c["p_loo"] for c in candidates])
        L_loo = _safe_logit(P_loo)
        pi = np.array([c["prior_w"] for c in candidates], dtype=np.float64)
        pi /= pi.sum()
        kl_coef = 2.0 / max(n, 16)
        p_cap = (1.0 - 1.0 / (n * C + 2.0)) if self.enable_laplace else (1.0 - 1e-5)

        def stack_obj(u):
            w = softmax(u)
            pm = np.clip(np.minimum(expit(L_loo @ w), p_cap), 1e-6, 1.0 - 1e-6)
            nll = -np.mean(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))
            sece = _soft_ece_np(y, pm, n_bins=12, sigma=0.07)
            kl = np.sum(w * np.log(np.clip(w, 1e-12, 1.0) / np.clip(pi, 1e-12, 1.0)))
            return float(nll + 0.35 * sece + kl_coef * kl)

        loos = np.array([c["loo_nll"] for c in candidates])
        u0 = np.clip(np.log(pi + 1e-12) - 0.5 * n * (loos - np.min(loos)), -8.0, 0.0)
        res = minimize(stack_obj, u0, method="BFGS", options={"maxiter": 40})
        self.weights = softmax(res.x)
        self.candidates = candidates

        mu_cal = L_loo @ self.weights
        reg_t = 4.0 / max(n / 16.0, 1.0)

        def post_t_obj(u_arr):
            a = math.exp(float(np.clip(u_arr[0], -0.45, 0.45)))
            pm = np.clip(np.minimum(expit(a * mu_cal), p_cap), 1e-6, 1.0 - 1e-6)
            nll = -np.mean(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))
            sece = _soft_ece_np(y, pm, n_bins=12, sigma=0.07)
            return float(nll + 0.50 * sece + 0.5 * reg_t * (u_arr[0] ** 2))

        res_t = minimize(post_t_obj, [0.0], method="BFGS", options={"maxiter": 25})
        self.post_scale = math.exp(float(np.clip(res_t.x[0], -0.45, 0.45)))

        p_cal_loo = expit(self.post_scale * mu_cal)
        pvar_cal = ((P_loo - p_cal_loo[:, None]) ** 2) @ self.weights
        self._cal_pvar_q99 = float(np.quantile(pvar_cal, 0.99))

        if self.has_rep and R_cal is not None:
            F_raw = np.column_stack(
                [_safe_logit(top1), margin, negent, R_cal[:, 0], R_cal[:, 1]]
            )
            keep = np.std(F_raw, axis=0) > 1e-4
            if keep.sum() < 3:
                keep = np.array([True, True, True, False, False])
            self._ood_keep = keep
            F_cal = F_raw[:, keep]
            df_dim = int(keep.sum())
            chi2_map = {3: 11.34, 4: 13.28, 5: 15.09}
            chi2_99 = chi2_map.get(df_dim, 15.09)
        else:
            self._ood_keep = None
            F_cal = np.column_stack([_safe_logit(top1), margin, negent])
            df_dim = 3
            chi2_99 = 11.34
        self._ood_mu = F_cal.mean(axis=0)
        self._ood_sd = np.maximum(F_cal.std(axis=0), 1e-3)
        F_std = (F_cal - self._ood_mu) / self._ood_sd
        self._ood_inv = np.linalg.inv(np.cov(F_std.T) + 0.25 * np.eye(df_dim))
        self._mahal_thresh = chi2_99 * (n + 2.0 * df_dim) / max(n - df_dim, 4.0)
        return self

    def _predict_candidate(
        self, c, logits, y_pred, p_ts, l_ts, X_res, margin, R_te=None, s_te_anchor=None
    ):
        kind = c["kind"]
        if kind == "ts":
            return np.clip(p_ts, 1e-6, 1.0 - 1e-6)
        elif kind == "ts_lap":
            return np.clip(
                (self.n_cal * p_ts + 1.0) / (self.n_cal + 2.0), 1e-6, 1.0 - 1e-6
            )
        elif kind == "ets":
            m = c["model"]
            pm = (
                m["w"][0] * softmax(logits / m["base_T"], axis=1)
                + m["w"][1] * softmax(logits, axis=1)
                + m["w"][2] / self.C
            )
            return np.clip(np.max(pm, axis=1), 1e-6, 1.0 - 1e-6)
        elif kind == "mts":
            m = c["model"]
            Zs = np.clip((margin[:, None] - m["mu"]) / m["sd"], -4.0, 4.0)
            X = np.column_stack([np.ones(len(logits)), Zs])
            T = np.exp(np.clip(X @ m["theta"], -3.0, 3.5))
            return np.clip(
                np.max(softmax(logits / T[:, None], axis=1), axis=1), 1e-6, 1.0 - 1e-6
            )
        elif kind == "mts_rep":
            m = c["model"]
            Z = np.column_stack([margin, R_te[:, 0], R_te[:, 1]])
            Zs = np.clip((Z - m["mu"]) / m["sd"], -4.0, 4.0)
            X = np.column_stack([np.ones(len(logits)), Zs])
            T = np.exp(np.clip(X @ m["theta"], -3.0, 3.5))
            return np.clip(
                np.max(softmax(logits / T[:, None], axis=1), axis=1), 1e-6, 1.0 - 1e-6
            )
        elif kind == "sdir":
            m = c["model"]
            pm = softmax(
                (logits / m["base_T"]) * (1.0 + m["d"][None, :]) + m["b"][None, :],
                axis=1,
            )
            return np.clip(pm[np.arange(len(logits)), y_pred], 1e-6, 1.0 - 1e-6)
        elif kind == "odir":
            m = c["model"]
            pm = softmax(
                (logits / m["base_T"]) @ (np.eye(self.C) + m["dW"]) + m["b"][None, :],
                axis=1,
            )
            return np.clip(pm[np.arange(len(logits)), y_pred], 1e-6, 1.0 - 1e-6)
        elif kind == "res_logit":
            p, _ = _predict_residual_bayes(c["model"], X_res, l_ts)
            return p
        elif kind == "res_rep":
            X_rep = np.column_stack([X_res[:, 0], X_res[:, 2], X_res[:, 3], R_te])
            p, _ = _predict_residual_bayes(c["model"], X_rep, l_ts)
            return p
        elif kind == "dyadic_part":
            return np.clip(
                np.interp(s_te_anchor, c["centers"], c["vals"]), 1e-6, 1.0 - 1e-6
            )
        raise ValueError(kind)

    def predict(self, logits, h=None, W=None, b=None):
        logits = np.asarray(logits, dtype=np.float64)
        if logits.ndim != 2 or logits.shape[1] != self.C:
            raise ValueError("Test logits must have the fitted number of classes.")
        if self.has_rep and (h is None or np.shape(h) != (len(logits), self.h_dim)):
            raise ValueError("Provide test features matching the calibration features.")
        N = len(logits)
        y_pred = np.argmax(logits, axis=1)
        probs, top1, margin, logmargin, negent, pmargin, z_std, energy_gap = (
            _extract_logit_features(logits)
        )
        p_ts = np.max(softmax(logits / self.ts_T, axis=1), axis=1)
        l_ts = _safe_logit(p_ts)
        X_res = np.column_stack([margin, logmargin, negent, pmargin, z_std, energy_gap])

        R_te = (
            self._extract_rep_invariants(h, is_cal=False)
            if (self.has_rep and h is not None)
            else None
        )
        p0_te = self._predict_candidate(
            self.anchor, logits, y_pred, p_ts, l_ts, X_res, margin, R_te
        )
        s_te_anchor = _safe_logit(p0_te)

        M = len(self.candidates)
        preds = np.zeros((N, M))
        for j, c in enumerate(self.candidates):
            preds[:, j] = self._predict_candidate(
                c, logits, y_pred, p_ts, l_ts, X_res, margin, R_te, s_te_anchor
            )

        L_te = _safe_logit(preds)
        mu_raw = L_te @ self.weights
        p_cal = expit(self.post_scale * mu_raw)

        pvar_te = ((preds - p_cal[:, None]) ** 2) @ self.weights
        excess_pvar = 16.0 * np.maximum(pvar_te - self._cal_pvar_q99, 0.0)
        if self.has_rep and R_te is not None and self._ood_keep is not None:
            F_te = np.column_stack(
                [_safe_logit(top1), margin, negent, R_te[:, 0], R_te[:, 1]]
            )[:, self._ood_keep]
        else:
            F_te = np.column_stack([_safe_logit(top1), margin, negent])
        F_te_std = (F_te - self._ood_mu) / self._ood_sd
        mahal = np.sum((F_te_std @ self._ood_inv) * F_te_std, axis=1)
        excess_ood = np.maximum(mahal - self._mahal_thresh, 0.0) / max(
            self.n_cal / 4.0, 4.0
        )
        v_ood_total = self.ood_temper_scale * (excess_pvar + excess_ood)

        batch_shift_var = 0.0
        if self.transductive and N >= 32:
            z_shift = np.abs(F_te_std.mean(axis=0))
            thresh = 2.0 / math.sqrt(max(self.n_cal, 16)) + 0.15
            excess_batch = float(np.mean(np.maximum(z_shift - thresh, 0.0)))
            batch_shift_var = 2.5 * (excess_batch**2) + 1.2 * excess_batch

        alpha_ood = 1.0 - 1.0 / np.sqrt(
            1.0 + (math.pi / 8.0) * (v_ood_total + batch_shift_var)
        )
        if self.ts_T < 0.98:
            p_base = (1.0 - alpha_ood) * p_cal + alpha_ood * np.minimum(p_cal, top1)
            p_raw = (1.0 - 0.65 * alpha_ood) * p_base + (0.65 * alpha_ood) * (
                1.0 / self.C
            )
        else:
            p_raw = (1.0 - alpha_ood) * p_cal + alpha_ood * (1.0 / self.C)

        p_cap = (
            (1.0 - 1.0 / (self.n_cal * self.C + 2.0))
            if self.enable_laplace
            else (1.0 - 1e-5)
        )
        p_mean = np.clip(np.minimum(p_raw, p_cap), 1e-5, 1.0 - 1e-5)
        rank_sc = np.clip(expit(mu_raw), 1e-5, 1.0 - 1e-5)
        return p_mean, rank_sc
