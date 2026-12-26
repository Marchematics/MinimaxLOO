import math
import numpy as np
from scipy.special import softmax, expit, logsumexp
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _extract_top1(logits):
    probs = softmax(logits, axis=1)
    top1 = np.max(probs, axis=1)
    zs = np.sort(logits, axis=1)
    margin = zs[:, -1] - zs[:, -2]
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    norm_ent = ent / max(math.log(logits.shape[1]), 1e-6)
    return probs, top1, margin, norm_ent


def _platt_map(s_cal, y_bin, s_te, lam=1.0):
    mu = float(np.mean(s_cal))
    sd = float(max(np.std(s_cal), 1e-4))
    xc = np.clip((s_cal - mu) / sd, -5.0, 5.0)
    xt = np.clip((s_te - mu) / sd, -5.0, 5.0)
    Xc = np.column_stack([np.ones(len(xc)), xc])
    Xt = np.column_stack([np.ones(len(xt)), xt])
    reg = np.array([0.1, lam], dtype=np.float64)

    def lg(w):
        z = np.clip(Xc @ w, -20.0, 20.0)
        p = expit(z)
        nll = -np.sum(
            y_bin * np.log(np.clip(p, 1e-12, 1.0))
            + (1.0 - y_bin) * np.log(np.clip(1.0 - p, 1e-12, 1.0))
        )
        return float(nll + 0.5 * np.sum(reg * w * w)), Xc.T @ (p - y_bin) + reg * w

    w = minimize(lg, [0.0, 1.0], jac=True, method="BFGS", options={"maxiter": 35}).x
    return np.clip(expit(np.clip(Xt @ w, -20.0, 20.0)), 1e-6, 1.0 - 1e-6)


def fit_ts_analytical(logits, y_true, prior_var=1e6):
    """Analytical-gradient BFGS Temperature Scaling (Guo et al. ICML 2017)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)
    rows = np.arange(n)

    def obj_grad(u_arr):
        u = float(np.clip(u_arr[0], -3.0, 4.0))
        inv_T = math.exp(-u)
        p = softmax(logits * inv_T, axis=1)
        nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
        ez = np.sum(p * logits, axis=1)
        g = -inv_T * np.sum(ez - logits[rows, y_true]) + u / prior_var
        return float(nll + 0.5 * (u * u) / prior_var), np.array([g])

    res = minimize(obj_grad, [0.0], jac=True, method="BFGS", options={"maxiter": 45})
    return math.exp(float(np.clip(res.x[0], -3.0, 4.0)))


class BaseCalibrator:
    name = "Base"
    venue = "---"
    uses_rep = False
    uses_unlabeled_target = False

    def fit(self, logits, y_true, h=None, W=None, b=None, logits_te=None, h_te=None):
        raise NotImplementedError

    def predict(self, logits, h=None, W=None, b=None):
        raise NotImplementedError


class Uncalibrated(BaseCalibrator):
    name = "Uncalibrated"
    venue = "---"

    def fit(self, logits, y_true, **kw):
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits, axis=1), axis=1)
        return p, p


class TempScaling(BaseCalibrator):
    name = "TempScaling"
    venue = "ICML'17"

    def fit(self, logits, y_true, **kw):
        self.T = fit_ts_analytical(logits, y_true, prior_var=1e6)
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits / self.T, axis=1), axis=1)
        return p, p


class MAPTempScaling(BaseCalibrator):
    name = "MAP-TempScaling"
    venue = "ICML'17"

    def fit(self, logits, y_true, **kw):
        self.T = fit_ts_analytical(logits, y_true, prior_var=2.25)
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits / self.T, axis=1), axis=1)
        return p, p


class VectorScaling(BaseCalibrator):
    name = "VectorScaling"
    venue = "ICML'17"

    def fit(self, logits, y_true, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        rows = np.arange(n)
        lam = 0.5 if C <= 100 else 2.0

        def obj_grad(params):
            w, b = params[:C], params[C:]
            p = softmax(logits * w[None, :] + b[None, :], axis=1)
            nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
            diff = p.copy()
            diff[rows, y_true] -= 1.0
            gw = np.sum(diff * logits, axis=0) + lam * (w - 1.0)
            gb = np.sum(diff, axis=0) + lam * b
            reg = 0.5 * lam * (np.sum((w - 1.0) ** 2) + np.sum(b**2))
            return float(nll + reg), np.concatenate([gw, gb])

        init = np.concatenate([np.ones(C), np.zeros(C)])
        res = minimize(
            obj_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 50}
        )
        self.w, self.b = res.x[:C], res.x[C:]
        return self

    def predict(self, logits, **kw):
        probs = softmax(logits * self.w[None, :] + self.b[None, :], axis=1)
        top1_idx = np.argmax(logits, axis=1)
        conf = probs[np.arange(len(logits)), top1_idx]
        return conf, conf


class DirichletCalODIR(BaseCalibrator):
    name = "DirichletCal"
    venue = "NeurIPS'19"

    def fit(self, logits, y_true, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        self.C = C
        if C > 40:
            self.mode = "diag"
            lp = np.log(np.clip(softmax(logits, axis=1), 1e-7, 1.0))
            rows = np.arange(n)
            lam = 1.0

            def obj_grad(params):
                d, b = params[:C], params[C:]
                p = softmax(lp * (1.0 + d[None, :]) + b[None, :], axis=1)
                nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
                diff = p.copy()
                diff[rows, y_true] -= 1.0
                gd = np.sum(diff * lp, axis=0) + lam * d
                gb = np.sum(diff, axis=0) + lam * b
                return float(
                    nll + 0.5 * lam * (np.sum(d * d) + np.sum(b * b))
                ), np.concatenate([gd, gb])

            res = minimize(
                obj_grad,
                np.zeros(2 * C),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 45},
            )
            self.d, self.b = res.x[:C], res.x[C:]
        else:
            self.mode = "full"
            lp = np.log(np.clip(softmax(logits, axis=1), 1e-7, 1.0))
            rows = np.arange(n)
            Y_oh = np.zeros((n, C), dtype=np.float64)
            Y_oh[rows, y_true] = 1.0
            lam_off, lam_diag = 5.0, 1.0
            reg_W = np.full((C, C), lam_off, dtype=np.float64)
            np.fill_diagonal(reg_W, lam_diag)

            def obj_grad(theta):
                dW = theta[: C * C].reshape(C, C)
                b = theta[C * C :]
                p = softmax(lp @ (np.eye(C) + dW) + b[None, :], axis=1)
                nll = -np.sum(Y_oh * np.log(np.clip(p, 1e-12, 1.0)))
                diff = p - Y_oh
                gW = lp.T @ diff + reg_W * dW
                gb = np.sum(diff, axis=0) + lam_diag * b
                loss = (
                    nll + 0.5 * np.sum(reg_W * dW * dW) + 0.5 * lam_diag * np.sum(b * b)
                )
                return float(loss), np.concatenate([gW.ravel(), gb])

            res = minimize(
                obj_grad,
                np.zeros(C * C + C),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 45},
            )
            self.dW = res.x[: C * C].reshape(C, C)
            self.b = res.x[C * C :]
        return self

    def predict(self, logits, **kw):
        lp = np.log(np.clip(softmax(logits, axis=1), 1e-7, 1.0))
        if self.mode == "diag":
            probs = softmax(lp * (1.0 + self.d[None, :]) + self.b[None, :], axis=1)
        else:
            probs = softmax(lp @ (np.eye(self.C) + self.dW) + self.b[None, :], axis=1)
        top1_idx = np.argmax(logits, axis=1)
        conf = probs[np.arange(len(logits)), top1_idx]
        return conf, conf


class EnsembleTS(BaseCalibrator):
    name = "EnsembleTS"
    venue = "ICML'20"

    def fit(self, logits, y_true, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        rows = np.arange(n)
        self.T = fit_ts_analytical(logits, y_true, prior_var=1e6)
        p_t = softmax(logits / self.T, axis=1)
        p_1 = softmax(logits, axis=1)
        p_u = np.full_like(p_1, 1.0 / C)

        def obj(u):
            w = softmax(u)
            pm = w[0] * p_t + w[1] * p_1 + w[2] * p_u
            return -float(np.mean(np.log(np.clip(pm[rows, y_true], 1e-12, 1.0))))

        res = minimize(
            obj, [1.5, -0.5, -2.0], method="Nelder-Mead", options={"maxiter": 100}
        )
        self.w = softmax(res.x)
        return self

    def predict(self, logits, **kw):
        C = logits.shape[1]
        probs = (
            self.w[0] * softmax(logits / self.T, axis=1)
            + self.w[1] * softmax(logits, axis=1)
            + self.w[2] / C
        )
        p = np.max(probs, axis=1)
        return p, p


class SplineCal(BaseCalibrator):
    name = "SplineCal"
    venue = "ICLR'21"

    def fit(self, logits, y_true, **kw):
        from scipy.interpolate import PchipInterpolator

        _, top1, _, _ = _extract_top1(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        order = np.argsort(top1)
        s = top1[order]
        y = corr[order]
        n = len(s)
        n_knots = min(6, max(2, n // 8))
        edges = np.quantile(s, np.linspace(0.0, 1.0, n_knots + 1))
        edges = np.unique(np.concatenate([[0.0], edges, [1.0]]))
        cum_y = np.zeros(len(edges))
        for j in range(1, len(edges)):
            m = (s >= edges[j - 1]) & (s <= edges[j])
            cum_y[j] = cum_y[j - 1] + (
                float(np.mean(y[m])) if np.any(m) else float(np.mean(y))
            ) * (edges[j] - edges[j - 1])
        if len(edges) < 3:
            self.const = float(np.clip(corr.mean(), 1e-3, 1.0 - 1e-3))
            self.deriv = None
        else:
            pchip = PchipInterpolator(edges, cum_y)
            self.deriv = pchip.derivative()
            self.const = None
        return self

    def predict(self, logits, **kw):
        _, top1, _, _ = _extract_top1(logits)
        if self.deriv is None:
            conf = np.full(len(logits), self.const)
        else:
            conf = np.clip(self.deriv(np.clip(top1, 0.0, 1.0)), 1e-4, 1.0 - 1e-4)
        return conf, conf


class SLpNML(BaseCalibrator):
    name = "SL-pNML"
    venue = "NeurIPS'21"
    uses_rep = True

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, logits, y_true, h=None, **kw):
        self.T = fit_ts_analytical(logits, y_true, prior_var=4.0)
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        self.fnorm = np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        X = feat / self.fnorm  # (n, d) unit-normalized representation
        self.X_cal = X
        n = len(X)
        K = X @ X.T + self.lam * np.eye(n)
        self.K_inv = np.linalg.pinv(K)
        return self

    def predict(self, logits, h=None, **kw):
        probs = np.clip(softmax(logits / self.T, axis=1), 1e-8, 1.0)
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        Xt = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        A = Xt @ self.X_cal.T  # (N, n)
        quad = np.sum((A @ self.K_inv) * A, axis=1)
        x_perp2 = np.maximum((1.0 - quad) / self.lam, 0.0)
        g = x_perp2 / (1.0 + x_perp2)  # in [0, 1)
        pg = np.power(probs, g[:, None])
        unnorm = probs / np.maximum(probs + (1.0 - probs) * pg, 1e-12)
        q = unnorm / np.maximum(np.sum(unnorm, axis=1, keepdims=True), 1e-12)
        top1_idx = np.argmax(logits, axis=1)
        conf = np.clip(q[np.arange(len(logits)), top1_idx], 1e-5, 1.0 - 1e-5)
        return conf, conf


class PTSCal(BaseCalibrator):
    name = "PTS"
    venue = "ECCV'22"

    def __init__(self, top_k=10, epochs=140, lr=1.5e-2):
        self.top_k = top_k
        self.epochs = epochs
        self.lr = lr

    def _feat(self, z):
        k = min(self.top_k, z.shape[1])
        zs = np.sort(z, axis=1)[:, -k:]
        return zs

    def fit(self, logits, y_true, **kw):
        torch.manual_seed(42)
        X = self._feat(logits)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-4)
        Xs = torch.as_tensor(
            np.clip((X - self.mu) / self.sd, -5.0, 5.0), dtype=torch.float32
        )
        z = torch.as_tensor(logits, dtype=torch.float32)
        y = torch.as_tensor(y_true, dtype=torch.long)
        C = logits.shape[1]
        y_oh = F.one_hot(y, num_classes=C).float()
        k = X.shape[1]
        net = nn.Sequential(
            nn.Linear(k, 5), nn.ReLU(), nn.Linear(5, 5), nn.ReLU(), nn.Linear(5, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-3)
        best_loss = 1e9
        best_state = None
        for _ in range(self.epochs):
            opt.zero_grad()
            T = F.softplus(net(Xs)).view(-1, 1) + 0.1
            probs = F.softmax(z / T, dim=1)
            loss = ((probs - y_oh) ** 2).sum(dim=1).mean()
            loss.backward()
            opt.step()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, logits, **kw):
        with torch.no_grad():
            X = self._feat(logits)
            Xs = torch.as_tensor(
                np.clip((X - self.mu) / self.sd, -5.0, 5.0), dtype=torch.float32
            )
            z = torch.as_tensor(logits, dtype=torch.float32)
            T = F.softplus(self.net(Xs)).view(-1, 1) + 0.1
            probs = F.softmax(z / T, dim=1).numpy().astype(np.float64)
            conf = np.max(probs, axis=1)
        return conf, conf


class ViMCal(BaseCalibrator):
    name = "ViM"
    venue = "CVPR'22"
    uses_rep = True

    def fit(self, logits, y_true, h=None, **kw):
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        self.corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        r = min(16, max(2, len(feat) // 4), feat.shape[1])
        self.mu = feat.mean(axis=0)
        self.pca = PCA(n_components=r, random_state=0).fit(feat - self.mu)
        res_c = np.linalg.norm(
            (feat - self.mu)
            - self.pca.inverse_transform(self.pca.transform(feat - self.mu)),
            axis=1,
        )
        en_c = logsumexp(logits, axis=1)
        self.alpha = float(np.mean(np.abs(en_c)) / max(np.mean(res_c), 1e-4))
        self.sc_cal = en_c - self.alpha * res_c
        return self

    def predict(self, logits, h=None, **kw):
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        res_t = np.linalg.norm(
            (feat - self.mu)
            - self.pca.inverse_transform(self.pca.transform(feat - self.mu)),
            axis=1,
        )
        sc_te = logsumexp(logits, axis=1) - self.alpha * res_t
        conf = _platt_map(self.sc_cal, self.corr, sc_te, lam=1.0)
        return conf, sc_te


class DeepKNNCal(BaseCalibrator):
    name = "Deep kNN"
    venue = "ICML'22"
    uses_rep = True

    def fit(self, logits, y_true, h=None, **kw):
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        self.corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        self.hn = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        self.k = min(5, max(2, len(feat) // 8))
        sim = self.hn @ self.hn.T
        np.fill_diagonal(sim, -2.0)
        self.sc_cal = np.mean(np.sort(sim, axis=1)[:, -self.k :], axis=1)
        return self

    def predict(self, logits, h=None, **kw):
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        ht = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        sc_te = np.mean(np.sort(ht @ self.hn.T, axis=1)[:, -self.k :], axis=1)
        conf = _platt_map(self.sc_cal, self.corr, sc_te, lam=1.0)
        return conf, sc_te


class AdaTSCal(BaseCalibrator):
    name = "AdaTS"
    venue = "AAAI'23"

    def __init__(self, epochs=140, lr=1.5e-2):
        self.epochs = epochs
        self.lr = lr

    def _feats(self, logits):
        probs, top1, margin, norm_ent = _extract_top1(logits)
        z_max = np.max(logits, axis=1)
        z_std = np.std(logits, axis=1)
        return np.column_stack([_safe_logit(top1), margin, norm_ent, z_max, z_std])

    def fit(self, logits, y_true, **kw):
        torch.manual_seed(42)
        X = self._feats(logits)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-4)
        Xs = torch.as_tensor(
            np.clip((X - self.mu) / self.sd, -5.0, 5.0), dtype=torch.float32
        )
        z = torch.as_tensor(logits, dtype=torch.float32)
        y = torch.as_tensor(y_true, dtype=torch.long)
        net = nn.Sequential(nn.Linear(5, 16), nn.ReLU(), nn.Linear(16, 1))
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-2)
        best_loss = 1e9
        best_state = None
        for _ in range(self.epochs):
            opt.zero_grad()
            T = F.softplus(net(Xs)).view(-1, 1) + 0.1
            loss = F.cross_entropy(z / T, y)
            loss.backward()
            opt.step()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, logits, **kw):
        with torch.no_grad():
            X = self._feats(logits)
            Xs = torch.as_tensor(
                np.clip((X - self.mu) / self.sd, -5.0, 5.0), dtype=torch.float32
            )
            z = torch.as_tensor(logits, dtype=torch.float32)
            T = F.softplus(self.net(Xs)).view(-1, 1) + 0.1
            probs = F.softmax(z / T, dim=1).numpy().astype(np.float64)
            conf = np.max(probs, axis=1)
        return conf, conf


class ProCal(BaseCalibrator):
    name = "ProCal"
    venue = "NeurIPS'23"
    uses_rep = True

    def fit(self, logits, y_true, h=None, **kw):
        self.T = fit_ts_analytical(logits, y_true, prior_var=4.0)
        p_ts = np.max(softmax(logits / self.T, axis=1), axis=1)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        self.hn = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        self.k = min(5, max(2, len(feat) // 8))
        sim = self.hn @ self.hn.T
        np.fill_diagonal(sim, -2.0)
        dist_c = np.sqrt(
            np.maximum(2.0 - 2.0 * np.sort(sim, axis=1)[:, -self.k :], 0.0)
        ).mean(axis=1)
        self.d_mu = float(dist_c.mean())
        self.d_sd = float(max(dist_c.std(), 1e-4))
        prox_c = np.exp(-np.clip((dist_c - self.d_mu) / self.d_sd, -3.0, 3.0))
        X = np.column_stack([_safe_logit(p_ts), np.log(np.clip(prox_c, 1e-3, 1e3))])
        self.x_mu = X.mean(axis=0)
        self.x_sd = np.maximum(X.std(axis=0), 1e-4)
        Xs = np.column_stack([np.ones(len(X)), (X - self.x_mu) / self.x_sd])
        reg = np.array([0.05, 0.5, 0.5])

        def lg(w):
            z = np.clip(Xs @ w, -20.0, 20.0)
            p = expit(z)
            nll = -np.sum(
                corr * np.log(np.clip(p, 1e-12, 1.0))
                + (1.0 - corr) * np.log(np.clip(1.0 - p, 1e-12, 1.0))
            )
            return float(nll + 0.5 * np.sum(reg * w * w)), Xs.T @ (p - corr) + reg * w

        self.w = minimize(
            lg, [0.0, 1.0, 0.0], jac=True, method="BFGS", options={"maxiter": 40}
        ).x
        return self

    def predict(self, logits, h=None, **kw):
        p_ts = np.max(softmax(logits / self.T, axis=1), axis=1)
        feat = h if h is not None else logits
        feat = np.asarray(feat, dtype=np.float64)
        ht = feat / np.maximum(np.linalg.norm(feat, axis=1, keepdims=True), 1e-8)
        sim_t = np.sort(ht @ self.hn.T, axis=1)[:, -self.k :]
        dist_t = np.sqrt(np.maximum(2.0 - 2.0 * sim_t, 0.0)).mean(axis=1)
        prox_t = np.exp(-np.clip((dist_t - self.d_mu) / self.d_sd, -3.0, 3.0))
        X = np.column_stack([_safe_logit(p_ts), np.log(np.clip(prox_t, 1e-3, 1e3))])
        Xs = np.column_stack(
            [np.ones(len(X)), np.clip((X - self.x_mu) / self.x_sd, -5.0, 5.0)]
        )
        conf = np.clip(expit(np.clip(Xs @ self.w, -20.0, 20.0)), 1e-5, 1.0 - 1e-5)
        return conf, conf


class GroupCal(BaseCalibrator):
    name = "GroupCal"
    venue = "NeurIPS'23"
    uses_rep = True

    def fit(self, logits, y_true, h=None, **kw):
        from sklearn.cluster import KMeans

        _, top1, margin, norm_ent = _extract_top1(logits)
        y_true = np.asarray(y_true, dtype=np.int64)
        n = len(y_true)
        self.T_global = fit_ts_analytical(logits, y_true, prior_var=2.25)
        G = max(2, min(4, n // 12))
        if h is not None:
            hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
            r = min(8, max(2, n // 4), hn.shape[1])
            self.pca = PCA(n_components=r, random_state=0).fit(hn)
            F_sem = np.column_stack(
                [self.pca.transform(hn), _safe_logit(top1), norm_ent]
            )
        else:
            self.pca = None
            F_sem = np.column_stack([_safe_logit(top1), margin, norm_ent])
        self.f_mu = F_sem.mean(axis=0)
        self.f_sd = np.maximum(F_sem.std(axis=0), 1e-4)
        Fs = np.clip((F_sem - self.f_mu) / self.f_sd, -5.0, 5.0)
        self.km = KMeans(n_clusters=G, n_init=5, random_state=42).fit(Fs)
        g_ids = self.km.labels_
        self.Ts = []
        for g in range(G):
            m = g_ids == g
            if np.sum(m) >= 6:
                self.Ts.append(fit_ts_analytical(logits[m], y_true[m], prior_var=1.5))
            else:
                self.Ts.append(self.T_global)
        self.Ts = np.array(self.Ts)
        return self

    def predict(self, logits, h=None, **kw):
        _, top1, margin, norm_ent = _extract_top1(logits)
        if self.pca is not None and h is not None:
            hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
            F_sem = np.column_stack(
                [self.pca.transform(hn), _safe_logit(top1), norm_ent]
            )
        else:
            F_sem = np.column_stack([_safe_logit(top1), margin, norm_ent])
        Fs = np.clip((F_sem - self.f_mu) / self.f_sd, -5.0, 5.0)
        gidx = self.km.predict(Fs)
        T = self.Ts[gidx]
        conf = np.max(softmax(logits / T[:, None], axis=1), axis=1)
        return conf, conf


class FeatureClippingCal(BaseCalibrator):
    name = "Feature Clipping"
    venue = "AAAI'25"
    uses_rep = True

    def fit(self, logits, y_true, h=None, W=None, b=None, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n = len(y_true)
        rows = np.arange(n)
        if h is None or W is None or h.shape[1] != W.shape[1]:
            self.has_head = False
            self.T = fit_ts_analytical(logits, y_true, prior_var=1e6)
            return self
        self.has_head = True
        h = np.asarray(h, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        raw_z = h @ W.T + (b[None, :] if b is not None else 0.0)
        denom = float(np.sum(raw_z * raw_z))
        self.scale = float(np.sum(raw_z * logits) / max(denom, 1e-8))
        err_raw = float(np.mean((self.scale * raw_z - logits) ** 2))
        hn = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
        raw_zn = hn @ W.T + (b[None, :] if b is not None else 0.0)
        scale_n = float(
            np.sum(raw_zn * logits) / max(float(np.sum(raw_zn * raw_zn)), 1e-8)
        )
        err_n = float(np.mean((scale_n * raw_zn - logits) ** 2))
        self.use_norm = err_n < err_raw
        if self.use_norm:
            self.scale = scale_n
            h_use = hn
        else:
            h_use = h
        self.b_vec = b if b is not None else np.zeros(W.shape[0], dtype=np.float64)
        qs = [0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 1.00]
        best_nll = 1e18
        best_c = np.inf
        best_T = 1.0
        for q in qs:
            c = np.inf if q >= 1.0 else float(np.quantile(h_use, q))
            hc = np.minimum(h_use, c)
            zc = self.scale * (hc @ W.T + self.b_vec[None, :])
            T = fit_ts_analytical(zc, y_true, prior_var=1e6)
            p = softmax(zc / T, axis=1)
            nll = float(-np.mean(np.log(np.clip(p[rows, y_true], 1e-12, 1.0))))
            if nll < best_nll:
                best_nll = nll
                best_c = c
                best_T = T
        self.c = best_c
        self.T = best_T
        return self

    def predict(self, logits, h=None, W=None, b=None, **kw):
        if not self.has_head or h is None or W is None:
            p = np.max(softmax(logits / self.T, axis=1), axis=1)
            return p, p
        h = np.asarray(h, dtype=np.float64)
        W = np.asarray(W, dtype=np.float64)
        h_use = (
            h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-8)
            if self.use_norm
            else h
        )
        hc = np.minimum(h_use, self.c)
        zc = self.scale * (hc @ W.T + self.b_vec[None, :])
        probs = softmax(zc / self.T, axis=1)
        top1_idx = np.argmax(logits, axis=1)
        conf = probs[np.arange(len(logits)), top1_idx]
        return conf, conf


class SMART(BaseCalibrator):
    name = "SMART"
    venue = "ICML'26"

    def __init__(self, epochs=300, lr=5e-3):
        self.epochs = epochs
        self.lr = lr

    def fit(self, logits, y_true, **kw):
        torch.manual_seed(42)
        z = torch.as_tensor(logits, dtype=torch.float32)
        y = torch.as_tensor(y_true, dtype=torch.long)
        top2 = torch.topk(z, k=2, dim=1).values
        m = top2[:, 0] - top2[:, 1]
        self.m_mean = float(m.mean())
        self.m_std = float(max(float(m.std()), 1e-6))
        m_norm = (m - self.m_mean) / self.m_std
        net = nn.Sequential(
            nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        centers = (torch.arange(15, dtype=torch.float32) + 0.5) / 15.0
        best_loss = 1e9
        best_state = None
        for _ in range(self.epochs):
            opt.zero_grad()
            T = F.softplus(net(m_norm.view(-1, 1))).view(-1) + 0.1
            probs = F.softmax(z / T.unsqueeze(1), dim=1)
            confs, preds = probs.max(dim=1)
            accs = preds.eq(y).float()
            w = torch.exp(-0.5 * ((confs[:, None] - centers[None, :]) / 0.05) ** 2)
            w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
            masses = w.sum(dim=0).clamp_min(1e-12)
            b_conf = (w * confs[:, None]).sum(dim=0) / masses
            b_acc = (w * accs[:, None]).sum(dim=0) / masses
            loss = ((masses / len(y)) * torch.sqrt((b_conf - b_acc) ** 2 + 1e-6)).sum()
            loss.backward()
            opt.step()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_state = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, logits, **kw):
        with torch.no_grad():
            z = torch.as_tensor(logits, dtype=torch.float32)
            top2 = torch.topk(z, k=2, dim=1).values
            m = top2[:, 0] - top2[:, 1]
            m_norm = (m - self.m_mean) / self.m_std
            T = F.softplus(self.net(m_norm.view(-1, 1))).view(-1) + 0.1
            probs = F.softmax(z / T.unsqueeze(1), dim=1).numpy().astype(np.float64)
            conf = np.max(probs, axis=1)
        return conf, conf


def _estimate_density_ratio(logits_s, logits_t, h_s=None, h_t=None, normalize=True):
    """Domain classifier density-ratio weights w(x) = P_t(x) / P_s(x) for TransCal & CPCS."""

    def feat_fn(z, h):
        _, t1, m, ne = _extract_top1(z)
        fl = np.column_stack([_safe_logit(t1), m, ne, logsumexp(z, axis=1)])
        if h is not None:
            return np.column_stack([fl, np.log1p(np.linalg.norm(h, axis=1))])
        return fl

    Xs = feat_fn(logits_s, h_s)
    Xt = feat_fn(logits_t, h_t)
    X = np.vstack([Xs, Xt])
    mu = X.mean(axis=0)
    sd = np.maximum(X.std(axis=0), 1e-4)
    X_s = np.clip((X - mu) / sd, -5.0, 5.0)
    y_dom = np.concatenate([np.zeros(len(Xs)), np.ones(len(Xt))])
    clf = LogisticRegression(C=0.5, max_iter=150).fit(X_s, y_dom)
    p_t = np.clip(clf.predict_proba(X_s[: len(Xs)])[:, 1], 0.05, 0.95)
    w = (p_t / (1.0 - p_t)) * (len(Xs) / max(len(Xt), 1))
    w = np.clip(w, 0.1, 10.0)
    if normalize:
        w /= np.mean(w)
    return w


class CPCSCal(BaseCalibrator):
    name = "CPCS"
    venue = "AISTATS'20"
    uses_unlabeled_target = True

    def fit(self, logits, y_true, h=None, logits_te=None, h_te=None, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n = len(y_true)
        rows = np.arange(n)
        if logits_te is None or len(logits_te) < 16:
            self.T = fit_ts_analytical(logits, y_true, prior_var=4.0)
            return self
        w = _estimate_density_ratio(logits, logits_te, h, h_te, normalize=False)

        def obj_grad(u_arr):
            u = float(np.clip(u_arr[0], -3.0, 4.0))
            inv_T = math.exp(-u)
            p = softmax(logits * inv_T, axis=1)
            nll = -np.sum(w * np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
            ez = np.sum(p * logits, axis=1)
            g = -inv_T * np.sum(w * (ez - logits[rows, y_true])) + 0.1 * u
            return float(nll + 0.05 * u * u), np.array([g])

        res = minimize(
            obj_grad, [0.0], jac=True, method="BFGS", options={"maxiter": 45}
        )
        self.T = math.exp(float(np.clip(res.x[0], -3.0, 4.0)))
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits / self.T, axis=1), axis=1)
        return p, p


class TransCal(BaseCalibrator):
    name = "TransCal"
    venue = "NeurIPS'20"
    uses_unlabeled_target = True

    def fit(self, logits, y_true, h=None, logits_te=None, h_te=None, **kw):
        y_true = np.asarray(y_true, dtype=np.int64)
        n = len(y_true)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        if logits_te is None or len(logits_te) < 16:
            self.T = fit_ts_analytical(logits, y_true, prior_var=4.0)
            return self
        w = _estimate_density_ratio(logits, logits_te, h, h_te, normalize=False)

        def obj(u_arr):
            T = math.exp(float(np.clip(u_arr[0], -2.5, 3.5)))
            conf_s = np.max(softmax(logits / T, axis=1), axis=1)
            conf_t = np.max(softmax(logits_te / T, axis=1), axis=1)
            err_s = 1.0 - corr
            iw_err = np.mean(w * err_s)
            cov_ew = np.cov(w * err_s, w)[0, 1]
            var_w = max(np.var(w), 1e-4)
            eta = np.clip(-cov_ew / var_w, -1.0, 1.0)
            est_target_err = np.clip(iw_err + eta * (np.mean(w) - 1.0), 0.01, 0.99)
            est_target_acc = 1.0 - est_target_err
            gap = (float(np.mean(conf_t)) - est_target_acc) ** 2
            iw_brier = float(np.mean(w * ((conf_s - corr) ** 2)))
            return gap + 0.5 * iw_brier + 0.01 * (u_arr[0] ** 2)

        res = minimize(obj, [0.0], method="Nelder-Mead", options={"maxiter": 100})
        self.T = math.exp(float(np.clip(res.x[0], -2.5, 3.5)))
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits / self.T, axis=1), axis=1)
        return p, p


class BatchTS(BaseCalibrator):
    name = "Batch-TS"
    venue = "Standard"
    uses_unlabeled_target = True

    def fit(self, logits, y_true, logits_te=None, **kw):
        T0 = fit_ts_analytical(logits, y_true, prior_var=4.0)
        if logits_te is None or len(logits_te) < 16:
            self.T = T0
            return self
        _, t1_s, m_s, ne_s = _extract_top1(logits)
        _, t1_t, m_t, ne_t = _extract_top1(logits_te)
        z_m = max(0.0, (np.mean(m_s) - np.mean(m_t)) / max(np.std(m_s), 1e-3))
        z_e = max(0.0, (np.mean(ne_t) - np.mean(ne_s)) / max(np.std(ne_s), 1e-3))
        shift = 0.5 * (z_m + z_e)
        self.T = T0 * math.exp(0.35 * max(0.0, shift - 0.3))
        return self

    def predict(self, logits, **kw):
        p = np.max(softmax(logits / self.T, axis=1), axis=1)
        return p, p


def get_modern_id_baselines():
    return [
        Uncalibrated(),
        TempScaling(),
        MAPTempScaling(),
        VectorScaling(),
        DirichletCalODIR(),
        EnsembleTS(),
        SplineCal(),
        SLpNML(),
        PTSCal(),
        ViMCal(),
        DeepKNNCal(),
        AdaTSCal(),
        ProCal(),
        GroupCal(),
        FeatureClippingCal(),
        SMART(),
    ]


def get_modern_shift_baselines():
    return get_modern_id_baselines() + [
        CPCSCal(),
        TransCal(),
        BatchTS(),
    ]
