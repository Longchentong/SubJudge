"""Training-only PCA, consensus regression and a personalized Gaussian linear readout."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


class FastPCA:
    """Train-only standardized unwhitened PCA (power=1.0)."""

    def __init__(self, X: np.ndarray, tr_idx: np.ndarray, max_dim: int = 256):
        Xf = X.astype(np.float64)
        self.mu = Xf[tr_idx].mean(0, keepdims=True)
        self.sd = Xf[tr_idx].std(0, keepdims=True) + 1e-6
        Z = (Xf - self.mu) / self.sd
        Ztr = Z[tr_idx]
        _, S, Vt = np.linalg.svd(Ztr, full_matrices=False)
        k = min(max_dim, Vt.shape[0])
        self.proj = Z @ Vt[:k].T
        self.s = S[:k] / np.sqrt(max(len(tr_idx) - 1, 1))

    def get(self, d: int, power: float = 1.0) -> np.ndarray:
        return self.proj[:, :d] * (self.s[:d] ** (power - 1.0))[None, :]


def norm_block(Z: np.ndarray, tr_mask: np.ndarray, w: float) -> np.ndarray:
    Zf = Z.astype(np.float64)
    Zs = (Zf - Zf[tr_mask].mean(0, keepdims=True)) / (Zf[tr_mask].std(0, keepdims=True) + 1e-6)
    Zs /= np.linalg.norm(Zs, axis=1, keepdims=True) + 1e-8
    return Zs * np.sqrt(w)


def pool_centered_means(
    n_items: int, tr_mask: np.ndarray, user_pairs: list[tuple[np.ndarray, np.ndarray]]
):
    ys = np.zeros(n_items, dtype=np.float64)
    yc = np.zeros(n_items, dtype=np.float64)
    for ims, y in user_pairs:
        if len(ims):
            np.add.at(ys, ims, y - y.mean())
            np.add.at(yc, ims, 1.0)
    obs = np.where((yc > 0) & tr_mask)[0]
    return obs, ys[obs] / yc[obs], yc[obs]


def fit_krr(
    K_all: np.ndarray,
    obs: np.ndarray,
    y_bar: np.ndarray,
    w_obs: np.ndarray,
    lams: tuple[float, ...] = (1.0, 5.0, 20.0, 80.0, 300.0),
) -> np.ndarray:
    K_obs = K_all[obs]
    sw = np.sqrt(w_obs)
    KW = K_obs * sw[:, None]
    yW = y_bar * sw
    perm = np.random.default_rng(123).permutation(len(obs))
    folds = np.array_split(perm, 5)
    G = KW.T @ KW
    b = KW.T @ yW
    eye_m = np.eye(K_all.shape[1], dtype=np.float64)
    best = (-2.0, lams[0])
    for lam in lams:
        oof = np.empty(len(obs), dtype=np.float64)
        for fi in range(5):
            va = folds[fi]
            Gt = G - KW[va].T @ KW[va]
            bt = b - KW[va].T @ yW[va]
            oof[va] = K_obs[va] @ np.linalg.solve(Gt + lam * eye_m, bt)
        r = float(spearmanr(oof, y_bar).correlation)
        if r > best[0]:
            best = (r, lam)
    return K_all @ np.linalg.solve(G + best[1] * eye_m, b)


def assemble_features_and_blocks(
    X_base: np.ndarray,
    K_all: np.ndarray,
    tr_mask: np.ndarray,
    primary_blocks: list[tuple[np.ndarray, np.ndarray]],
    aux_bt_blocks: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Assemble 481-D Phi = [g_std, X_base] and per-rater (gi, gy, bi, bdeb) training blocks.

    When aux_bt_blocks is None, fits single-source KRR crowd g_nl and sets empty aux blocks.
    When aux_bt_blocks is provided, performs multi-fidelity debiasing.
    """
    n_items = X_base.shape[0]
    if aux_bt_blocks is None:
        obs, yb, w = pool_centered_means(n_items, tr_mask, primary_blocks)
        g_pred = fit_krr(K_all, obs, yb, w, lams=(1.0, 5.0, 20.0, 80.0, 300.0))
        g_std = ((g_pred - g_pred[tr_mask].mean()) / (g_pred[tr_mask].std() + 1e-6))[:, None]
        Phi = np.concatenate([g_std, X_base], axis=1)
        empty_i = np.zeros(0, dtype=np.int64)
        empty_y = np.zeros(0, dtype=np.float64)
        blocks = [
            (gi.astype(np.int64), gy.astype(np.float64), empty_i, empty_y) for gi, gy in primary_blocks
        ]
        return Phi, blocks

    # Multi-fidelity debiasing
    g_bt = fit_krr(
        K_all, *pool_centered_means(n_items, tr_mask, aux_bt_blocks), lams=(1.0, 5.0, 20.0, 80.0, 300.0)
    )
    obs, yb, w = pool_centered_means(n_items, tr_mask, primary_blocks)
    gb = g_bt[obs] - np.average(g_bt[obs], weights=w)
    ybc = yb - np.average(yb, weights=w)
    alpha = float(np.sum(w * gb * ybc) / (np.sum(w * gb * gb) + 1e-8))
    g_hyb = alpha * g_bt + fit_krr(
        K_all, obs, ybc - alpha * gb, w, lams=(5.0, 20.0, 80.0, 300.0, 1200.0, 5000.0)
    )

    gss = gdf = bss = bdf = 0.0
    for (gi, gy), (bi_all, by_all) in zip(primary_blocks, aux_bt_blocks):
        if len(gi) >= 2:
            r = (gy - gy.mean()) - (g_hyb[gi] - g_hyb[gi].mean())
            gss += float(r @ r)
            gdf += len(gi) - 1
        if len(bi_all) >= 2:
            r = (by_all - by_all.mean()) - (g_bt[bi_all] - g_bt[bi_all].mean())
            bss += float(r @ r)
            bdf += len(bi_all) - 1
    a_res = float(np.sqrt((gss / max(gdf, 1.0) + 1e-6) / (bss / max(bdf, 1.0) + 1e-6)))
    g_std = ((g_hyb - g_hyb[tr_mask].mean()) / (g_hyb[tr_mask].std() + 1e-6))[:, None]
    Phi = np.concatenate([g_std, X_base], axis=1)

    blocks = []
    for (gi, gy), (bi_all, by_all) in zip(primary_blocks, aux_bt_blocks):
        g_set = set(gi.tolist())
        mask = np.array([im not in g_set for im in bi_all], dtype=bool)
        bi = bi_all[mask].astype(np.int64)
        by = by_all[mask].astype(np.float64)
        if len(bi) >= 2:
            bc = by - by.mean()
            # Align aux residuals and shift to user's GT level (if available) for intercept-aware recipes
            g_mean = float(gy.mean()) if len(gi) >= 1 else 0.0
            bdeb_centered = (g_hyb[bi] - g_hyb[bi].mean()) + a_res * (bc - (g_bt[bi] - g_bt[bi].mean()))
            bdeb = g_mean + bdeb_centered
        else:
            bi = np.zeros(0, dtype=np.int64)
            bdeb = np.zeros(0, dtype=np.float64)
        blocks.append((gi.astype(np.int64), gy.astype(np.float64), bi, bdeb))
    return Phi, blocks


def fit_prior(
    Phi: np.ndarray,
    blocks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    lam0: float,
    w_bt: float = 0.35,
) -> dict:
    """Fit ridge coefficients including an intercept for each training rater."""
    n_items, D = Phi.shape
    Phi_aug = np.concatenate([np.ones((n_items, 1), dtype=np.float64), Phi], axis=1)
    reg = lam0 * np.eye(D + 1, dtype=np.float64)
    reg[0, 0] = 1e-2  # light ridge on intercept
    reg[1, 1] = min(lam0, 1.0)  # light ridge on crowd score g(x)
    W = []
    all_y = []
    for gi, gy, bi, bdeb in blocks:
        if len(gi):
            all_y.append(gy)
        if len(gi) < 2 and len(bi) < 2:
            continue
        Am = reg.copy()
        bv = np.zeros(D + 1, dtype=np.float64)
        if len(gi) >= 2:
            Xg = Phi_aug[gi]
            Am += Xg.T @ Xg
            bv += Xg.T @ gy
        if len(bi) >= 2:
            Xb = Phi_aug[bi]
            Am += w_bt * (Xb.T @ Xb)
            bv += w_bt * (Xb.T @ bdeb)
        W.append(np.linalg.solve(Am, bv))
    W = np.asarray(W, dtype=np.float64)
    mu = W.mean(0)
    Sc = np.atleast_2d(np.cov(W.T))
    y_var = max(float(np.var(np.concatenate(all_y))), 1e-6) if all_y else 1.0
    return {"kind": "simple_aug", "mu": mu, "Sc": Sc, "y_var": y_var}


def features(hidden, std, mean, mask, primary, aux=None):
    """Combine the consensus score with 480 PCA components fitted on training images."""
    idx = np.flatnonzero(mask)
    parts = [(hidden, 256, 1.0), (std, 128, 0.5), (mean, 96, 0.5)]
    base = np.column_stack([FastPCA(x, idx, d).get(d) for x, d, _ in parts])
    raw = np.column_stack([norm_block(x, mask, w) for x, _, w in parts])
    lm = np.random.default_rng(123).choice(idx, 1500, replace=False) if len(idx) > 1500 else idx
    fl = raw[lm]
    dot = raw @ fl.T
    d2 = np.maximum((raw**2).sum(1, keepdims=True) + (fl**2).sum(1)[None, :] - 2 * dot, 0.0)
    sub = d2[lm]
    med = float(np.median(sub[sub > 0]))
    K = 0.5 * np.exp(-d2 / (2 * med)) + 0.3 * np.exp(-d2 / (0.5 * med)) + 0.2 * dot
    return assemble_features_and_blocks(base, K, mask, primary, aux)


def prior(stats, gamma, c_nu):
    cov = stats["Sc"]
    var = stats["y_var"]
    sigma = (1 - gamma) * cov + gamma * np.diag(np.diag(cov)) + 1e-6 * var * np.eye(len(cov))
    return stats["mu"], sigma, c_nu * var


def predict(prior, Phi, support, ratings, queries):
    """Condition on one person's support and return a score for each query."""
    mu, sigma, nu = prior
    x = np.column_stack([np.ones(len(queries)), Phi[queries]])
    if not len(support):
        return x @ mu
    z = np.column_stack([np.ones(len(support)), Phi[support]])
    k = z @ sigma @ z.T + nu * np.eye(len(support))
    w = mu + sigma @ (z.T @ np.linalg.solve(k, ratings.astype(float) - z @ mu))
    return x @ w
