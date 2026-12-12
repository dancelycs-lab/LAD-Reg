"""Spatial score disagreement in a coupled local registration surrogate."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2
from ._balanced import skew, update, prior_residual

PRIOR_THRESHOLD = float(np.sqrt(chi2.ppf(0.99, 6)))


def adjusted_information(J, w, r, labels, adjust=True):
    H = J.T @ (w[:, None] * J)
    g = J.T @ (w * r)
    eigen, U = np.linalg.eigh((H + H.T) / 2)
    keep = eigen > max(float(eigen[-1]) * 1e-8, 1e-12)
    U = U[:, keep]
    eigen = eigen[keep]
    if not len(eigen):
        return H * 0, g * 0, np.zeros(6), dict(rank=0, blocks=0, attenuation=[])
    d = -U @ ((U.T @ g) / eigen)
    _, lab = np.unique(labels, return_inverse=True)
    G = int(lab.max() + 1)
    if not adjust:
        resolved = (U * eigen) @ U.T
        return (
            resolved,
            -resolved @ d,
            d,
            dict(rank=len(eigen), blocks=G, attenuation=[1.0] * len(eigen)),
        )
    residual = r + J @ d
    scores = np.zeros((G, 6))
    np.add.at(scores, lab, J * (w * residual)[:, None])
    B = scores.T @ scores * (G / max(G - 1, 1))
    Q = U / np.sqrt(eigen)
    middle = np.eye(len(eigen)) + Q.T @ B @ Q
    root = U * np.sqrt(eigen)
    effective = root @ np.linalg.solve(middle, root.T)
    return (
        effective,
        -effective @ d,
        d,
        dict(
            rank=len(eigen),
            blocks=G,
            attenuation=(1 / np.linalg.eigvalsh(middle)).tolist(),
        ),
    )


def solve(
    source,
    target,
    normals,
    prior,
    covariance,
    *,
    adjust=True,
    robust_prior=False,
    sigma=0.01,
    distance=0.4,
    iterations=30,
    block_width=0.48,
    trace=None,
    source_normals=None,
    support_mode="none",
    validation="none", initial=None
):
    a = source.mean(0)
    ell = max(float(np.sqrt(np.mean(np.sum((source - a) ** 2, axis=1)))), 1e-3)
    scale = np.diag([1 / ell] * 3 + [1.0] * 3)
    T = prior.copy() if initial is None else initial.copy()
    tree = cKDTree(target)
    cells = np.floor((target - target.mean(0)) / block_width).astype(int)
    folds = cells.sum(axis=1) % 2
    _, labels = np.unique(
        cells,
        axis=0,
        return_inverse=True,
    )
    transport = np.eye(6)
    transport[3:, :3] = -skew(prior[:3, :3] @ a + prior[:3, 3])
    precision = np.linalg.inv(transport @ covariance @ transport.T + np.eye(6) * 1e-12)

    def motion_cost(z):
        q = float(max(z @ precision @ z, 0))
        n = np.sqrt(q)
        return (
            q
            if not robust_prior or n <= PRIOR_THRESHOLD
            else 2 * PRIOR_THRESHOLD * n - PRIOR_THRESHOLD**2
        )

    for iteration in range(iterations):
        x = source @ T[:3, :3].T + T[:3, 3]
        d, idx = tree.query(x)
        rev = cKDTree(x).query(target)[1]
        keep = (d < distance) & (rev[idx] == np.arange(len(source)))
        before_gate = int(keep.sum())
        agreement = None
        if source_normals is not None:
            transformed_normals = source_normals @ T[:3, :3].T
            agreement = np.abs(np.einsum('ij,ij->i', transformed_normals, normals[idx]))
            agreement = np.clip(agreement, 0.0, 1.0)
            if support_mode == "gate":
                keep &= agreement >= np.cos(np.deg2rad(30.0))
        if keep.sum() < 20:
            return prior.copy(), dict(status="prior_fallback", iterations=iteration)
        xx = x[keep]
        ii = idx[keep]
        nn = normals[ii]
        r = np.einsum("ij,ij->i", nn, xx - target[ii])
        J = np.c_[np.cross(xx - (T[:3, :3] @ a + T[:3, 3]), nn), nn] @ scale
        w = np.minimum(1.0, 1.345 * sigma / np.maximum(abs(r), 1e-12)) / sigma**2
        H, g, dg, diag = adjusted_information(J, w, r, labels[ii], adjust)
        if validation != "none":
            fg=[]; transfer=[]
            for fold in [0,1]:
                train=folds[ii]==fold; test=~train
                hf=J[train].T@(w[train,None]*J[train]);gf=J[train].T@(w[train]*r[train]);fg.append(gf)
                df=-np.linalg.pinv(hf,rcond=1e-8)@gf
                transfer.append(float((J[test].T@(w[test]*r[test]))@df))
            if validation=="stop" and any(v>=0 for v in transfer):
                diag.update(status="cross_region_stop",iterations=iteration,correspondences=int(keep.sum()),prior_weight=1.)
                return T,diag
        z = prior_residual(T, prior, a)
        B = np.empty((6, 6))
        for k in range(6):
            du = np.zeros(6)
            du[k] = 1e-6
            B[:, k] = (prior_residual(update(T, scale @ du, a), prior, a) - z) / 1e-6
        prior_weight = (
            min(1.0, PRIOR_THRESHOLD / max(np.sqrt(max(z @ precision @ z, 0)), 1e-12))
            if robust_prior
            else 1.0
        )
        current_q = float(max(z @ precision @ z, 0))
        proposal = dg.copy()
        proposal *= min(1.0, 0.3 / max(np.linalg.norm(scale @ proposal), 1e-12))
        proposed_z = prior_residual(update(T, scale @ proposal, a), prior, a)
        proposed_q = float(max(proposed_z @ precision @ proposed_z, 0))
        total = H + prior_weight * (B.T @ precision @ B)
        step = np.linalg.solve(
            (total + total.T) / 2 + np.eye(6) * 1e-8,
            -g - prior_weight * (B.T @ precision @ z),
        )
        physical = scale @ step
        step *= min(1.0, 0.3 / max(np.linalg.norm(physical), 1e-12))
        old = float(dg @ H @ dg) + motion_cost(z)
        accepted = False
        for fraction in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            du = fraction * step
            candidate = update(T, scale @ du, a)
            cost = float((du - dg) @ H @ (du - dg)) + motion_cost(
                prior_residual(candidate, prior, a)
            )
            if cost <= old + 1e-10:
                T = candidate
                accepted = True
                break
        if trace is not None:
            trace.append(dict(iteration=iteration, correspondences=int(keep.sum()), before_normal_gate=before_gate,
                              prior_q=current_q, geometric_proposal_q=proposed_q,
                              prior_weight=float(prior_weight),
                              mean_attenuation=float(np.mean(diag['attenuation'])) if diag['attenuation'] else 0.,
                              rank=int(diag['rank']), accepted=bool(accepted),
                              step_norm=float(np.linalg.norm(scale @ (fraction * step))),
                              geometry_proposal_norm=float(np.linalg.norm(scale @ dg))))
        if not accepted or np.linalg.norm(scale @ (fraction * step)) < 1e-6:
            break
    diag.update(
        status="ok",
        iterations=iteration + 1,
        correspondences=int(keep.sum()),
        prior_weight=prior_weight,
    )
    return T, diag
