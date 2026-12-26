import math
import numpy as np
from scipy.special import softmax, expit, gammaln
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _extract_top1_and_features(logits):
    probs = softmax(logits, axis=1)
    top1 = np.max(probs, axis=1)
    part = np.sort(logits, axis=1)
    margin = part[:, -1] - part[:, -2]
    ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    norm_ent = ent / max(math.log(logits.shape[1]), 1e-6)
    return probs, top1, margin, norm_ent


class BaseCalibrator:
    name = "Base"

    def fit(self, logits, y_true):
        raise NotImplementedError

    def predict(self, logits):
        """Returns (cal_conf, cal_probs_or_None, rank_score_or_None)."""
        raise NotImplementedError


class Uncalibrated(BaseCalibrator):
    name = "Uncalibrated"

    def fit(self, logits, y_true):
        return self

    def predict(self, logits):
        probs = softmax(logits, axis=1)
        conf = np.max(probs, axis=1)
        return conf, probs, conf


class TempScaling(BaseCalibrator):
    name = "TempScaling"

    def fit(self, logits, y_true):
        y_true = np.asarray(y_true, dtype=np.int64)

        def nll(log_t):
            T = math.exp(float(np.clip(log_t[0], -3.0, 4.0)))
            p = softmax(logits / T, axis=1)
            return -float(
                np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0)))
            )

        res = minimize(nll, [0.0], method="BFGS")
        self.T = math.exp(float(np.clip(res.x[0], -3.0, 4.0)))
        return self

    def predict(self, logits):
        probs = softmax(logits / self.T, axis=1)
        conf = np.max(probs, axis=1)
        return conf, probs, conf


class PlattScaling(BaseCalibrator):
    name = "PlattScaling"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.int64)
        s = _safe_logit(top1).reshape(-1, 1)
        if len(np.unique(corr)) < 2:
            self.const = float(np.clip(corr.mean(), 1e-3, 1 - 1e-3))
            self.clf = None
        else:
            self.clf = LogisticRegression(C=1e3, solver="lbfgs", max_iter=200)
            self.clf.fit(s, corr)
            self.const = None
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        if self.clf is None:
            conf = np.full(len(logits), self.const)
        else:
            conf = self.clf.predict_proba(_safe_logit(top1).reshape(-1, 1))[:, 1]
        return conf, None, conf


class IsotonicCal(BaseCalibrator):
    name = "Isotonic"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        self.iso = IsotonicRegression(
            y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip"
        )
        self.iso.fit(top1, corr)
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        conf = self.iso.predict(top1)
        return conf, None, conf


class BetaCal(BaseCalibrator):
    name = "BetaCal"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.int64)
        p = np.clip(top1, 1e-6, 1.0 - 1e-6)
        X = np.column_stack([np.log(p), -np.log(1.0 - p)])
        if len(np.unique(corr)) < 2:
            self.const = float(np.clip(corr.mean(), 1e-3, 1 - 1e-3))
            self.clf = None
        else:
            self.clf = LogisticRegression(C=10.0, solver="lbfgs", max_iter=200)
            self.clf.fit(X, corr)
            self.const = None
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        p = np.clip(top1, 1e-6, 1.0 - 1e-6)
        X = np.column_stack([np.log(p), -np.log(1.0 - p)])
        if self.clf is None:
            conf = np.full(len(logits), self.const)
        else:
            conf = self.clf.predict_proba(X)[:, 1]
        return conf, None, conf


class HistBinning(BaseCalibrator):
    name = "HistBinning"

    def __init__(self, n_bins=10):
        self.n_bins = n_bins

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        n = len(corr)
        B = max(2, min(self.n_bins, n // 4))
        edges = np.quantile(top1, np.linspace(0, 1, B + 1))
        edges[0] = -np.inf
        edges[-1] = np.inf
        self.edges = np.unique(edges)
        self.vals = []
        prior = corr.mean()
        for b in range(len(self.edges) - 1):
            m = (top1 > self.edges[b]) & (top1 <= self.edges[b + 1])
            if np.sum(m) > 0:
                self.vals.append(float(np.clip(corr[m].mean(), 1e-4, 1.0 - 1e-4)))
            else:
                self.vals.append(float(np.clip(prior, 1e-4, 1.0 - 1e-4)))
        self.vals = np.array(self.vals)
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        idx = np.clip(
            np.searchsorted(self.edges, top1, side="right") - 1, 0, len(self.vals) - 1
        )
        conf = self.vals[idx]
        return conf, None, conf


class BBQ(BaseCalibrator):
    """Bayesian Binning into Quantiles (Naeini et al. 2015)."""

    name = "BBQ"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        n = len(corr)
        max_b = min(15, max(2, int(round(n ** (1.0 / 3.0) * 2.0))))
        min_b = 1
        models = []
        log_scores = []
        N_prime = 2.0
        for B in range(min_b, max_b + 1):
            edges = np.quantile(top1, np.linspace(0, 1, B + 1))
            edges[0] = -np.inf
            edges[-1] = np.inf
            edges = np.unique(edges)
            nB = len(edges) - 1
            score = 0.0
            vals = np.zeros(nB)
            for b in range(nB):
                m = (top1 > edges[b]) & (top1 <= edges[b + 1])
                nb = float(np.sum(m))
                kb = float(np.sum(corr[m]))
                p_mid = float(np.mean(top1[m])) if nb > 0 else 0.5
                p_mid = min(max(p_mid, 1e-3), 1.0 - 1e-3)
                alpha = (N_prime / nB) * p_mid
                beta = (N_prime / nB) * (1.0 - p_mid)
                score += (
                    gammaln(alpha + beta)
                    - gammaln(nb + alpha + beta)
                    + gammaln(kb + alpha)
                    - gammaln(alpha)
                    + gammaln(nb - kb + beta)
                    - gammaln(beta)
                )
                vals[b] = (kb + alpha) / (nb + alpha + beta)
            models.append((edges, vals))
            log_scores.append(score)
        log_scores = np.array(log_scores)
        w = np.exp(log_scores - np.max(log_scores))
        self.weights = w / w.sum()
        self.models = models
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        conf = np.zeros(len(logits))
        for w, (edges, vals) in zip(self.weights, self.models):
            idx = np.clip(
                np.searchsorted(edges, top1, side="right") - 1, 0, len(vals) - 1
            )
            conf += w * vals[idx]
        return conf, None, conf


class VennAbers(BaseCalibrator):
    """Fast Inductive Venn-Abers Predictor (Vovk & Petej 2014)."""

    name = "VennAbers"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        order = np.argsort(top1)
        self.s_cal = top1[order]
        self.y_cal = corr[order]
        grid = np.unique(
            np.concatenate(
                [
                    [0.0],
                    np.quantile(
                        self.s_cal, np.linspace(0, 1, min(64, len(self.s_cal)))
                    ),
                    [1.0],
                ]
            )
        )
        p0_g, p1_g = [], []
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        for g in grid:
            s_aug = np.append(self.s_cal, g)
            iso.fit(s_aug, np.append(self.y_cal, 0.0))
            p0 = float(iso.predict([g])[0])
            iso.fit(s_aug, np.append(self.y_cal, 1.0))
            p1 = float(iso.predict([g])[0])
            p0_g.append(p0)
            p1_g.append(p1)
        self.grid = grid
        p0_g = np.array(p0_g)
        p1_g = np.array(p1_g)
        self.p_va = np.clip(
            p1_g / np.maximum(1.0 - p0_g + p1_g, 1e-6), 1e-4, 1.0 - 1e-4
        )
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        conf = np.interp(top1, self.grid, self.p_va)
        return conf, None, conf


class DirichletCal(BaseCalibrator):
    """ODIR-regularized Dirichlet Calibration (Kull et al. 2019)."""

    name = "DirichletCal"

    def fit(self, logits, y_true):
        probs = softmax(logits, axis=1)
        log_p = np.log(np.clip(probs, 1e-7, 1.0))
        y_true = np.asarray(y_true, dtype=np.int64)
        self.C = logits.shape[1]
        present = np.unique(y_true)
        if len(present) < 2 or len(y_true) < self.C + 4:
            self.ts = TempScaling().fit(logits, y_true)
            self.clf = None
        else:
            self.ts = None
            self.present = present
            self.clf = LogisticRegression(C=1.0, max_iter=200)
            self.clf.fit(log_p, y_true)
        return self

    def predict(self, logits):
        if self.clf is None:
            return self.ts.predict(logits)
        probs = softmax(logits, axis=1)
        log_p = np.log(np.clip(probs, 1e-7, 1.0))
        p_sub = self.clf.predict_proba(log_p)
        full = np.full((len(logits), self.C), 1e-7)
        for j, cls in enumerate(self.clf.classes_):
            full[:, cls] = p_sub[:, j]
        full /= full.sum(axis=1, keepdims=True)
        top1_idx = np.argmax(logits, axis=1)
        conf = full[np.arange(len(logits)), top1_idx]
        return conf, full, conf


class SampleMinmax(BaseCalibrator):
    """Fogel & Feder Sample Minmax / Add-1 Laplace binned predictor."""

    name = "SampleMinmax"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        n = len(corr)
        best_loo = 1e18
        best_model = None
        for B in range(1, min(12, max(2, n // 4)) + 1):
            edges = np.quantile(top1, np.linspace(0, 1, B + 1))
            edges[0] = -np.inf
            edges[-1] = np.inf
            edges = np.unique(edges)
            nB = len(edges) - 1
            vals = np.zeros(nB)
            loo = 0.0
            for b in range(nB):
                m = (top1 > edges[b]) & (top1 <= edges[b + 1])
                nb = int(np.sum(m))
                kb = int(np.sum(corr[m]))
                vals[b] = (kb + 1.0) / (nb + 2.0)
                if nb > 0:
                    if kb > 0:
                        loo += -kb * math.log(kb / (nb + 1.0))
                    if nb - kb > 0:
                        loo += -(nb - kb) * math.log((nb - kb) / (nb + 1.0))
            if loo < best_loo:
                best_loo = loo
                best_model = (edges, vals)
        self.edges, self.vals = best_model
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        idx = np.clip(
            np.searchsorted(self.edges, top1, side="right") - 1, 0, len(self.vals) - 1
        )
        conf = self.vals[idx]
        return conf, None, conf


class pNML(BaseCalibrator):
    """Predictive Normalized Maximum Likelihood (Fogel & Feder) for 1D logistic reliability."""

    name = "pNML"

    def fit(self, logits, y_true):
        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        s = _safe_logit(top1)
        self.s_mean = float(np.mean(s))
        self.s_std = float(max(np.std(s), 1e-3))
        xs = (s - self.s_mean) / self.s_std
        X = np.column_stack([np.ones_like(xs), xs])

        def loss_grad(w):
            z = np.clip(X @ w, -20, 20)
            p = expit(z)
            nll = -np.sum(
                corr * np.log(np.clip(p, 1e-12, 1))
                + (1 - corr) * np.log(np.clip(1 - p, 1e-12, 1))
            )
            reg = 0.5 * 0.5 * np.sum(w**2)
            g = X.T @ (p - corr) + 0.5 * w
            return nll + reg, g

        res = minimize(loss_grad, np.zeros(2), jac=True, method="BFGS")
        self.w = res.x
        p = expit(np.clip(X @ self.w, -20, 20))
        W = p * (1.0 - p)
        H = X.T @ (W[:, None] * X) + 0.5 * np.eye(2)
        self.H_inv = np.linalg.inv(H)
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        xs = (_safe_logit(top1) - self.s_mean) / self.s_std
        X = np.column_stack([np.ones_like(xs), xs])
        p0 = expit(np.clip(X @ self.w, -20, 20))
        h = np.sum((X @ self.H_inv) * X, axis=1)
        denom = 1.0 + p0 * (1.0 - p0) * h
        q1 = np.clip(p0 + p0 * (1.0 - p0) * h / denom, 1e-6, 1.0 - 1e-6)
        q0 = np.clip((1.0 - p0) + p0 * (1.0 - p0) * h / denom, 1e-6, 1.0 - 1e-6)
        conf = q1 / (q1 + q0)
        return conf, None, conf


class SMARTCal(BaseCalibrator):
    """SMART (Guo et al.): MarginTemperatureNet + Charbonnier-SoftECE."""

    name = "SMART"

    def __init__(self, epochs=300, lr=5e-3):
        self.epochs = epochs
        self.lr = lr

    def fit(self, logits, y_true):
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
        for ep in range(self.epochs):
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
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, logits):
        with torch.no_grad():
            z = torch.as_tensor(logits, dtype=torch.float32)
            top2 = torch.topk(z, k=2, dim=1).values
            m = top2[:, 0] - top2[:, 1]
            m_norm = (m - self.m_mean) / self.m_std
            T = F.softplus(self.net(m_norm.view(-1, 1))).view(-1) + 0.1
            probs = F.softmax(z / T.unsqueeze(1), dim=1).numpy().astype(np.float64)
            conf = np.max(probs, axis=1)
        return conf, probs, conf


class LLMConfCal(BaseCalibrator):
    """Strong LLM Confidence Calibration baseline (L2-regularized Margin + Entropy + Top1-Logit)."""

    name = "LLMConf"

    def _feats(self, logits):
        _, top1, margin, norm_ent = _extract_top1_and_features(logits)
        return np.column_stack([_safe_logit(top1), margin, norm_ent])

    def fit(self, logits, y_true):
        X = self._feats(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.int64)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 1e-4)
        Xs = (X - self.mu) / self.sd
        if len(np.unique(corr)) < 2:
            self.const = float(np.clip(corr.mean(), 1e-3, 1 - 1e-3))
            self.clf = None
        else:
            self.clf = LogisticRegression(C=1.0, max_iter=200)
            self.clf.fit(Xs, corr)
            self.const = None
        return self

    def predict(self, logits):
        if self.clf is None:
            conf = np.full(len(logits), self.const)
        else:
            Xs = (self._feats(logits) - self.mu) / self.sd
            conf = self.clf.predict_proba(Xs)[:, 1]
        return conf, None, conf


def get_all_baselines():
    return [
        Uncalibrated(),
        TempScaling(),
        PlattScaling(),
        IsotonicCal(),
        BetaCal(),
        HistBinning(),
        BBQ(),
        VennAbers(),
        DirichletCal(),
        SampleMinmax(),
        pNML(),
        SMARTCal(epochs=250),
        LLMConfCal(),
    ]


class VectorScaling(BaseCalibrator):
    """Vector Scaling (Guo et al. ICML 2017): per-class scale + bias."""

    name = "VectorScaling"

    def fit(self, logits, y_true):
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        rows = np.arange(n)

        def obj_grad(params):
            w, b = params[:C], params[C:]
            p = softmax(logits * w[None, :] + b[None, :], axis=1)
            nll = -np.sum(np.log(np.clip(p[rows, y_true], 1e-12, 1.0)))
            diff = p.copy()
            diff[rows, y_true] -= 1.0
            gw = np.sum(diff * logits, axis=0) + 0.5 * (w - 1.0)
            gb = np.sum(diff, axis=0) + 0.5 * b
            reg = 0.25 * (np.sum((w - 1.0) ** 2) + np.sum(b**2))
            return float(nll + reg), np.concatenate([gw, gb])

        init = np.concatenate([np.ones(C), np.zeros(C)])
        res = minimize(
            obj_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 50}
        )
        self.w, self.b = res.x[:C], res.x[C:]
        return self

    def predict(self, logits):
        probs = softmax(logits * self.w[None, :] + self.b[None, :], axis=1)
        top1_idx = np.argmax(logits, axis=1)
        conf = probs[np.arange(len(logits)), top1_idx]
        return conf, probs, conf


class EnsembleTS(BaseCalibrator):
    """Ensemble Temperature Scaling (Zhang et al. ICML 2020)."""

    name = "EnsembleTS"

    def fit(self, logits, y_true):
        y_true = np.asarray(y_true, dtype=np.int64)
        n, C = logits.shape
        rows = np.arange(n)
        ts = TempScaling().fit(logits, y_true)
        self.T = ts.T
        p_t = softmax(logits / self.T, axis=1)
        p_1 = softmax(logits, axis=1)
        p_u = np.full_like(p_1, 1.0 / C)

        def obj(u):
            w = softmax(u)
            pm = w[0] * p_t + w[1] * p_1 + w[2] * p_u
            return -float(np.mean(np.log(np.clip(pm[rows, y_true], 1e-12, 1.0))))

        res = minimize(
            obj, [1.0, 0.0, -2.0], method="Nelder-Mead", options={"maxiter": 100}
        )
        self.w = softmax(res.x)
        return self

    def predict(self, logits):
        C = logits.shape[1]
        p_t = softmax(logits / self.T, axis=1)
        p_1 = softmax(logits, axis=1)
        p_u = np.full_like(p_1, 1.0 / C)
        probs = self.w[0] * p_t + self.w[1] * p_1 + self.w[2] * p_u
        conf = np.max(probs, axis=1)
        return conf, probs, conf


class SplineCal(BaseCalibrator):
    """Spline Calibration (Gupta et al. ICLR 2021): natural cubic spline on top-1 probability."""

    name = "SplineCal"

    def fit(self, logits, y_true):
        from scipy.interpolate import UnivariateSpline

        _, top1, _, _ = _extract_top1_and_features(logits)
        corr = (np.argmax(logits, axis=1) == y_true).astype(np.float64)
        order = np.argsort(top1)
        s = top1[order]
        y = corr[order]
        su, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
        yu = np.bincount(inv, weights=y) / cnts
        if len(su) < 5:
            self.const = float(np.clip(corr.mean(), 1e-3, 1 - 1e-3))
            self.spl = None
        else:
            self.spl = UnivariateSpline(
                su, yu, w=np.sqrt(cnts), k=min(3, len(su) - 1), s=len(su) * 0.25
            )
            self.const = None
        return self

    def predict(self, logits):
        _, top1, _, _ = _extract_top1_and_features(logits)
        if self.spl is None:
            conf = np.full(len(logits), self.const)
        else:
            conf = np.clip(self.spl(top1), 1e-4, 1.0 - 1e-4)
        return conf, None, conf


class SMARTFast(BaseCalibrator):
    """Margin network trained with a smooth calibration loss."""

    name = "SMART"

    def __init__(self, epochs=150, lr=5e-3):
        self.epochs = epochs
        self.lr = lr

    def fit(self, logits, y_true):
        rng = np.random.default_rng(42)
        z = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        n, C = z.shape
        part = np.sort(z, axis=1)
        m = part[:, -1] - part[:, -2]
        self.m_mean = float(m.mean())
        self.m_std = float(max(m.std(), 1e-6))
        x = ((m - self.m_mean) / self.m_std)[:, None]  # (n, 1)
        y_pred = np.argmax(z, axis=1)
        acc = (y_pred == y).astype(np.float64)
        centers = (np.arange(15, dtype=np.float64) + 0.5) / 15.0

        W1 = rng.normal(0, 0.5, (1, 16))
        b1 = np.zeros(16)
        W2 = rng.normal(0, 0.25, (16, 16))
        b2 = np.zeros(16)
        W3 = rng.normal(0, 0.25, (16, 1))
        b3 = np.array([0.5])
        params = [W1, b1, W2, b2, W3, b3]
        m_adam = [np.zeros_like(p) for p in params]
        v_adam = [np.zeros_like(p) for p in params]
        best_loss = 1e9
        best_p = [p.copy() for p in params]

        for ep in range(1, self.epochs + 1):
            h1_pre = x @ params[0] + params[1]
            h1 = np.maximum(h1_pre, 0.0)
            h2_pre = h1 @ params[2] + params[3]
            h2 = np.maximum(h2_pre, 0.0)
            out = (h2 @ params[4] + params[5]).ravel()
            out_c = np.clip(out, -10.0, 10.0)
            sp = np.log1p(np.exp(out_c))
            T = sp + 0.1
            dT_dout = 1.0 / (1.0 + np.exp(-out_c))

            zt = z / T[:, None]
            probs = softmax(zt, axis=1)
            conf = probs[np.arange(n), y_pred]
            ez = np.sum(probs * z, axis=1)
            dconf_dT = conf * (ez - z[np.arange(n), y_pred]) / (T * T)

            diff = (conf[:, None] - centers[None, :]) / 0.05
            w_raw = np.exp(-0.5 * diff * diff)
            w_sum = np.maximum(w_raw.sum(axis=1, keepdims=True), 1e-12)
            w = w_raw / w_sum
            masses = np.maximum(w.sum(axis=0), 1e-12)
            b_conf = (w * conf[:, None]).sum(axis=0) / masses
            b_acc = (w * acc[:, None]).sum(axis=0) / masses
            gaps = b_conf - b_acc
            pen = np.sqrt(gaps * gaps + 1e-6)
            loss = float(np.sum((masses / n) * pen))
            if loss < best_loss:
                best_loss = loss
                best_p = [p.copy() for p in params]

            dpen_dgap = gaps / pen
            dloss_dconf = ((w * dpen_dgap[None, :]).sum(axis=1)) / n
            dloss_dout = (dloss_dconf * dconf_dT * dT_dout)[:, None]

            gW3 = h2.T @ dloss_dout
            gb3 = dloss_dout.sum(axis=0)
            dh2 = (dloss_dout @ params[4].T) * (h2_pre > 0)
            gW2 = h1.T @ dh2
            gb2 = dh2.sum(axis=0)
            dh1 = (dh2 @ params[2].T) * (h1_pre > 0)
            gW1 = x.T @ dh1
            gb1 = dh1.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]

            for j in range(6):
                m_adam[j] = 0.9 * m_adam[j] + 0.1 * grads[j]
                v_adam[j] = 0.999 * v_adam[j] + 0.001 * (grads[j] ** 2)
                mh = m_adam[j] / (1.0 - 0.9**ep)
                vh = v_adam[j] / (1.0 - 0.999**ep)
                params[j] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

        self.params = best_p
        return self

    def predict(self, logits):
        z = np.asarray(logits, dtype=np.float64)
        part = np.sort(z, axis=1)
        m = part[:, -1] - part[:, -2]
        x = ((m - self.m_mean) / self.m_std)[:, None]
        h1 = np.maximum(x @ self.params[0] + self.params[1], 0.0)
        h2 = np.maximum(h1 @ self.params[2] + self.params[3], 0.0)
        out = np.clip((h2 @ self.params[4] + self.params[5]).ravel(), -10.0, 10.0)
        T = np.log1p(np.exp(out)) + 0.1
        probs = softmax(z / T[:, None], axis=1)
        conf = np.max(probs, axis=1)
        return conf, probs, conf


def get_all_16_baselines():
    return [
        Uncalibrated(),
        TempScaling(),
        EnsembleTS(),
        VectorScaling(),
        PlattScaling(),
        IsotonicCal(),
        BetaCal(),
        SplineCal(),
        HistBinning(),
        BBQ(),
        VennAbers(),
        DirichletCal(),
        SampleMinmax(),
        pNML(),
        SMARTFast(epochs=150),
        LLMConfCal(),
    ]
