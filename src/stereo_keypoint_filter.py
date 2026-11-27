"""
Decides, jointly for the left and right views, which detected hole corresponds
to which 3D model point.

The matcher makes the decision jointly and geometrically:

1. Fit the ellipse (direct conic + RANSAC) and de-squash to get near-circular
   angles that are monotone in the true ring angle under perspective.
2. Enumerate every cyclic-order-preserving assignment of detections to model
   slots, with explicit skips, via a dynamic program. Cyclic order is
   preserved exactly under any homography, so this constraint is exact no
   matter how oblique the view.
3. Score each candidate with the mean of the left and right angular
   residuals, so the two views cannot disagree -- there is one labelling,
   evaluated in both images.
4. Re-score the survivors with the actual plane->image homography
   reprojection error in both views. This is the exact projective test and
   it is what breaks ties when the whitened-angle heuristic is ambiguous.
5. Add a temporal continuity term, so a marginally-better-scoring flip has
   to genuinely beat the incumbent to win.
6. When the top two labellings are nearly tied, let a stereo PnP scorer
   arbitrate.
7. Swap in a channel's runner-up heat-map peak if that lowers the
   reprojection error -- when the network is unsure the right hole is often
   the second peak.

The output is a SHARED model-index set with the matching 2D points from both
views, so "filter the same ones on the left and the right" is structural.

The viewing chirality is not searched: the object's front-facing direction
is a mandatory input to the pipeline, so the traversal direction is known.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * np.pi


def wrap_pi(x):
    """Wrap angle(s) (radians) into (-pi, pi]."""
    x = np.asarray(x, dtype=np.float64)
    return (x + np.pi) % TWO_PI - np.pi


# --------------------------------------------------------------------------- #
# direct-conic ellipse fit (Fitzgibbon-style total least squares), batched
# --------------------------------------------------------------------------- #

def _conic_design(pts: np.ndarray):
    """
    Design matrix for a general conic a x^2+b xy+c y^2+d x+e y+f = 0, with the
    isotropic scaling that keeps the SVD well conditioned. Accepts (..., K, 2)
    so a whole RANSAC batch is one call. Returns (D, unscale) where a null
    vector `p` of D maps back to real coefficients as `p / unscale`.
    """
    x = pts[..., 0]
    y = pts[..., 1]
    s = np.mean(np.hypot(x, y), axis=-1) + 1e-9
    D = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], axis=-1)
    one = np.ones_like(s)
    unscale = np.stack([s * s, s * s, s * s, s, s, one], axis=-1)
    return D / unscale[..., None, :], unscale


def _fit_conic(pts: np.ndarray) -> np.ndarray:
    """Fit a general conic to `pts`, batched: (..., K, 2) -> (..., 6)."""
    D, unscale = _conic_design(np.asarray(pts, np.float64))
    _, _, Vt = np.linalg.svd(D, full_matrices=True)
    return Vt[..., -1, :] / unscale


def _is_ellipse(p: np.ndarray) -> np.ndarray:
    """Vectorised real-ellipse test: negative discriminant, finite coefficients."""
    p = np.atleast_2d(p)
    disc = p[..., 1] ** 2 - 4.0 * p[..., 0] * p[..., 2]
    return (disc < 0) & np.all(np.isfinite(p), axis=-1)


def _conic_to_center_shape(p: np.ndarray):
    """Convert general-conic coefficients to (centre, (eigvals, eigvecs)) of
    the centred quadratic form Q' with X^T Q' X = 1 on the ellipse. Returns
    (None, None) if the conic is not a real, non-degenerate ellipse."""
    a, b, c, d, e, f = p
    Q = np.array([[a, b / 2.0], [b / 2.0, c]], dtype=np.float64)
    lin = np.array([d, e], dtype=np.float64)
    try:
        ctr = np.linalg.solve(Q, -lin / 2.0)
    except np.linalg.LinAlgError:
        return None, None

    def _fp(coef, centre):
        aa, bb, cc, dd, ee, ff = coef
        return (aa * centre[0] ** 2 + bb * centre[0] * centre[1] + cc * centre[1] ** 2
                + dd * centre[0] + ee * centre[1] + ff)

    fp = _fp(p, ctr)
    if fp >= -1e-12:
        p = -p
    a, b, c, d, e, f = p
    Q = np.array([[a, b / 2.0], [b / 2.0, c]], dtype=np.float64)
    fp = _fp(p, ctr)
    if fp >= -1e-12:
        return None, None
    Qn = Q / (-fp)
    w, V = np.linalg.eigh(Qn)
    if np.any(w <= 1e-12):
        return None, None
    return ctr, (w, V)


def _algebraic_residual(pts: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Sampson-style (gradient-normalised algebraic) distance of `pts` (K,2) to
    conic(s) `p`, which may be (6,) or (B,6). Returns (K,) or (B,K).
    """
    pts = np.asarray(pts, np.float64)
    p = np.asarray(p, np.float64)
    single = p.ndim == 1
    p = np.atleast_2d(p)
    x, y = pts[:, 0][None, :], pts[:, 1][None, :]
    a, b, c, d, e, f = (p[:, k][:, None] for k in range(6))
    val = a * x * x + b * x * y + c * y * y + d * x + e * y + f
    gx = 2 * a * x + b * y + d
    gy = b * x + 2 * c * y + e
    out = np.abs(val) / (np.hypot(gx, gy) + 1e-9)
    return out[0] if single else out


def robust_whitening(pts: np.ndarray, center: np.ndarray, ransac_iters: int = 32,
                      thresh_px: float = None, min_inliers: int = 5,
                      rng: np.random.Generator = None):
    """
    Fit an ellipse to `pts` with a direct-conic model, robustified by RANSAC
    over minimal 5-point subsets, then refit on the consensus set. RANSAC here
    mainly protects against an ill-conditioned sample producing a degenerate
    conic; 32 draws are needed for that, 8 measurably hurt.

    Returns
    -------
    c : (2,) fitted ellipse centre.
    T : (2,2) symmetric PD whitening matrix. For a centred point X = p - c,
        ||T @ X|| == 1 on the fitted ellipse.
    inlier_mask : (K,) bool, which input points fed the final fit.
    """
    pts = np.asarray(pts, np.float64)
    center = np.asarray(center, np.float64)
    K = len(pts)
    if K < 5:
        r = float(np.mean(np.linalg.norm(pts - center, axis=1))) if K else 1.0
        r = max(r, 1e-6)
        return center.copy(), np.eye(2) / r, np.ones(K, bool)

    if rng is None:
        rng = np.random.default_rng(0)
    if thresh_px is None:
        scale = float(np.mean(np.linalg.norm(pts - center, axis=1))) + 1e-6
        thresh_px = 0.05 * scale

    if K == 5:
        samples = np.arange(5)[None, :]
    else:
        samples = np.argsort(rng.random((int(ransac_iters), K)), axis=1)[:, :5]

    cand = _fit_conic(pts[samples])
    good = _is_ellipse(cand)

    best_mask, best_count = None, -1
    if good.any():
        res = _algebraic_residual(pts, cand[good])
        masks = res < thresh_px
        counts = masks.sum(axis=1)
        b = int(np.argmax(counts))
        best_count, best_mask = int(counts[b]), masks[b]

    if best_mask is None or best_count < min_inliers:
        best_mask = np.ones(K, bool)

    p = _fit_conic(pts[best_mask])
    ctr, shape = _conic_to_center_shape(p)
    if ctr is None:
        p = _fit_conic(pts)
        ctr, shape = _conic_to_center_shape(p)
    if ctr is None:
        r = max(float(np.mean(np.linalg.norm(pts - center, axis=1))), 1e-6)
        return center.copy(), np.eye(2) / r, best_mask

    w, V = shape
    T = (V * np.sqrt(w)[None, :]) @ V.T
    return ctr.astype(np.float64), T.astype(np.float64), best_mask


def whitened_angles(pts: np.ndarray, c: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Map `pts` through the ellipse->circle whitening transform `T` about
    centre `c` and return the resulting arctan2 angles (radians)."""
    pts = np.asarray(pts, np.float64)
    d = (pts - np.asarray(c, np.float64)) @ np.asarray(T, np.float64).T
    return np.arctan2(d[:, 1], d[:, 0])


def _axis_ratio(T) -> float:
    """Minor/major axis ratio of the fitted ellipse (~1 head on, ~0 edge on)."""
    ev = np.abs(np.linalg.eigvalsh(np.asarray(T, np.float64)))
    hi = float(ev.max())
    return float(ev.min() / hi) if hi > 1e-12 else 0.0


# --------------------------------------------------------------------------- #
# homography (DLT) fit / reprojection error
# --------------------------------------------------------------------------- #

def _normalise(pts: np.ndarray):
    c = pts.mean(axis=0)
    d = pts - c
    s = np.sqrt(2.0) / (np.mean(np.linalg.norm(d, axis=1)) + 1e-9)
    Tn = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    return d * s, Tn


def _dlt_rows(mn: np.ndarray, ino: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Vectorised DLT constraint rows. `mn` (N,2) normalised model, `ino` (...,N,2)
    normalised image points (leading batch dims allowed), `w` (N,) sqrt-weights.
    Returns (..., 2N, 9).
    """
    X, Y = mn[:, 0], mn[:, 1]
    u, v = ino[..., 0], ino[..., 1]
    shp = u.shape
    A = np.zeros(shp + (2, 9), np.float64)
    A[..., 0, 0] = -X; A[..., 0, 1] = -Y; A[..., 0, 2] = -1.0
    A[..., 0, 6] = u * X; A[..., 0, 7] = u * Y; A[..., 0, 8] = u
    A[..., 1, 3] = -X; A[..., 1, 4] = -Y; A[..., 1, 5] = -1.0
    A[..., 1, 6] = v * X; A[..., 1, 7] = v * Y; A[..., 1, 8] = v
    A *= w[:, None, None]
    return A.reshape(shp[:-1] + (2 * shp[-1], 9))


def _dlt_homography(model_pts: np.ndarray, img_pts: np.ndarray, weights: np.ndarray = None):
    """Weighted, normalised DLT homography fit, model_pts (N,2) -> img_pts
    (N,2), N >= 4. Returns the 3x3 H (H[2,2] == 1) or None."""
    model_pts = np.asarray(model_pts, np.float64)
    img_pts = np.asarray(img_pts, np.float64)
    N = len(model_pts)
    if N < 4:
        return None
    w = np.ones(N) if weights is None else np.sqrt(np.maximum(np.asarray(weights, np.float64), 1e-6))

    mn, Tm = _normalise(model_pts)
    ino, Ti = _normalise(img_pts)
    _, _, Vt = np.linalg.svd(_dlt_rows(mn, ino, w))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ti) @ Hn @ Tm
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)


def _apply_H(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64)
    ph = np.hstack([pts, np.ones((len(pts), 1))])
    proj = (H @ ph.T).T
    w = proj[:, 2:3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return proj[:, :2] / w


def homography_fit(model_pts: np.ndarray, img_pts: np.ndarray, labels: np.ndarray,
                    weights: np.ndarray = None):
    """
    Fit a plane->image homography from `model_pts[labels[i]]` -> `img_pts[i]`
    over the assigned rows (`labels[i] >= 0`), weighted by `weights`.

    Returns `rms_px`, the weighted RMS reprojection residual. (`inf` if the
    fit is impossible or degenerate.)
    """
    labels = np.asarray(labels, np.int64)
    sel = labels >= 0
    n = int(sel.sum())
    if n < 4:
        return float("inf")
    mp = np.asarray(model_pts, np.float64)[labels[sel]]
    ip = np.asarray(img_pts, np.float64)[sel]
    w = None if weights is None else np.asarray(weights, np.float64)[sel]
    H = _dlt_homography(mp, ip, w)
    if H is None or not np.all(np.isfinite(H)):
        return float("inf")
    res = np.linalg.norm(_apply_H(H, mp) - ip, axis=1)
    if w is None:
        rms = float(np.sqrt(np.mean(res ** 2)))
    else:
        wn = w / (w.sum() + 1e-12)
        rms = float(np.sqrt(np.sum(wn * res ** 2)))
    return rms


def dlt_rms_batch(model_pts: np.ndarray, img_pts: np.ndarray,
                   weights: np.ndarray = None) -> np.ndarray:
    """
    Weighted DLT reprojection rms for a BATCH of candidate image point sets
    against one fixed model: `model_pts` (N,2), `img_pts` (B,N,2) -> (B,).
    Every hypothesis is scored in a single stacked SVD.
    """
    model_pts = np.asarray(model_pts, np.float64)
    img_pts = np.asarray(img_pts, np.float64)
    if img_pts.ndim == 2:
        img_pts = img_pts[None]
    B, N, _ = img_pts.shape
    if N < 4 or len(model_pts) != N:
        return np.full(B, np.inf)

    if weights is None:
        raw = np.ones(N)
    else:
        raw = np.maximum(np.asarray(weights, np.float64), 1e-6)
    w = np.sqrt(raw)

    mn, _ = _normalise(model_pts)
    c = img_pts.mean(axis=1, keepdims=True)
    d = img_pts - c
    s = np.sqrt(2.0) / (np.mean(np.linalg.norm(d, axis=2), axis=1) + 1e-9)
    ino = d * s[:, None, None]

    try:
        _, _, Vt = np.linalg.svd(_dlt_rows(mn, ino, w))
    except np.linalg.LinAlgError:
        return np.full(B, np.inf)
    Hn = Vt[:, -1, :].reshape(B, 3, 3)

    ph = np.concatenate([np.broadcast_to(mn, (B, N, 2)), np.ones((B, N, 1))], axis=2)
    proj = np.einsum("bij,bnj->bni", Hn, ph)
    z = proj[..., 2:3]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    res = np.linalg.norm(proj[..., :2] / z - ino, axis=2) / s[:, None]

    wn = raw / (raw.sum() + 1e-12)
    rms = np.sqrt(np.sum(wn[None, :] * res ** 2, axis=1))
    bad = ~np.all(np.isfinite(Hn.reshape(B, -1)), axis=1)
    rms[bad] = np.inf
    return rms


# --------------------------------------------------------------------------- #
# cyclic-order-preserving assignment DP
# --------------------------------------------------------------------------- #

def _cyclic_dp_batch(cost: np.ndarray, gate: float, skip_cost: float):
    """
    Order-preserving weighted alignment, solved for a whole batch of
    hypotheses at once. `cost` is (B, n, M): for hypothesis b, row i is a
    detection in fixed cyclic order and column p is a model ring slot in
    fixed cyclic order (both already rotated to that hypothesis' reference by
    the caller). Each detection is either skipped (cost `skip_cost`) or
    assigned to a column strictly greater than the column used by the
    previous assigned detection; earlier unused columns are skipped for free.

    dp'[p+1] = cost[i, p] + min_{s <= p} dp[s]      (prefix minimum)

    Returns (total (B,), col_for_row (B, n)) with entries in [-1, M), -1 for
    a skipped detection.
    """
    cost = np.nan_to_num(np.asarray(cost, np.float64), nan=np.inf,
                          posinf=np.inf, neginf=np.inf)
    B, n, M = cost.shape
    if n == 0 or M == 0:
        return np.zeros(B), np.full((B, n), -1, np.int64)

    dp = np.full((B, M + 1), np.inf)
    dp[:, 0] = 0.0
    back_state = np.zeros((B, n, M + 1), np.int32)
    back_col = np.full((B, n, M + 1), -1, np.int32)

    cols = np.arange(M)
    states = np.arange(M + 1, dtype=np.int32)

    for i in range(n):
        c = np.where(cost[:, i, :] <= gate, cost[:, i, :], np.inf)
        head = dp[:, :M]
        pmin = np.minimum.accumulate(head, axis=1)
        parg = np.maximum.accumulate(np.where(head <= pmin, cols[None, :], -1), axis=1)

        assign = c + pmin
        dp_new = dp + skip_cost
        bs = np.broadcast_to(states, (B, M + 1)).copy()
        bc = np.full((B, M + 1), -1, np.int32)

        better = assign < dp_new[:, 1:]
        dp_new[:, 1:] = np.where(better, assign, dp_new[:, 1:])
        bs[:, 1:] = np.where(better, parg.astype(np.int32), bs[:, 1:])
        bc[:, 1:] = np.where(better, cols[None, :].astype(np.int32), bc[:, 1:])

        back_state[:, i] = bs
        back_col[:, i] = bc
        dp = dp_new

    j = np.argmin(dp, axis=1)
    bi = np.arange(B)
    total = dp[bi, j]
    col_for_row = np.full((B, n), -1, np.int64)
    for i in range(n - 1, -1, -1):
        col_for_row[:, i] = back_col[bi, i, j]
        j = back_state[bi, i, j].astype(np.int64)
    return total, col_for_row


def cyclic_match(model_ang: np.ndarray, aL: np.ndarray, aR: np.ndarray,
                  gate: float, skip_cost: float, topk: int):
    """
    Enumerate cyclic-order-preserving labellings of the `n` detections
    (already sorted into cyclic order in `aL`/`aR`) against the `M` model ring
    slots described by `model_ang`, via the order-preserving DP above.

    The object's spin (which model slot the first detection corresponds to)
    is the only combinatorial unknown. Every rotation of the model sequence is
    tried, because the DP itself is a linear (non-wraparound) alignment.
    Temporal continuity is applied later as a soft prior, not as a gate here:
    the ring is close enough to rotationally symmetric that a hard window can
    lock in a wrong labelling.

    Returns the top-k hypotheses, each a dict with:
        labels     (n,) int64 model-slot index per detection in `aL`'s order,
                   or -1 for a skipped detection.
        cost       total DP cost (angular units).
        n_assigned number of non-skipped detections.
    """
    aL = np.asarray(aL, np.float64)
    aR = np.asarray(aR, np.float64)
    model_ang = np.asarray(model_ang, np.float64)
    n, M = len(aL), len(model_ang)
    if n == 0 or M == 0:
        return []

    model_order = np.argsort(model_ang)
    mang_sorted = model_ang[model_order]

    rolls = np.stack([np.roll(np.arange(n), -k) for k in range(n)])

    pos_roll = np.stack([np.roll(np.arange(M), -k) for k in range(M)])
    mroll_idx = model_order[pos_roll]
    mang_roll = mang_sorted[pos_roll]
    m_rel = (mang_roll - mang_roll[:, :1]) % TWO_PI

    sel = np.stack(np.meshgrid(np.arange(n), np.arange(M), indexing="ij"),
                   axis=-1).reshape(-1, 2)

    dL = (aL[rolls] - aL[rolls[:, :1]]) % TWO_PI
    dR = (aR[rolls] - aR[rolls[:, :1]]) % TWO_PI
    dL_h, dR_h = dL[sel[:, 0]], dR[sel[:, 0]]
    m_h = m_rel[sel[:, 1]]

    cost = 0.5 * (np.abs(wrap_pi(dL_h[:, :, None] - m_h[:, None, :]))
                  + np.abs(wrap_pi(dR_h[:, :, None] - m_h[:, None, :])))

    total, col = _cyclic_dp_batch(cost, gate, skip_cost)

    mrolls = mroll_idx[sel[:, 1]]
    has_col = col >= 0
    mapped = np.take_along_axis(mrolls, np.clip(col, 0, M - 1), axis=1)
    labels = np.full((len(sel), n), -1, np.int64)
    np.put_along_axis(labels, rolls[sel[:, 0]], np.where(has_col, mapped, -1), axis=1)

    n_assigned = (labels >= 0).sum(axis=1)
    alive = np.isfinite(total) & (n_assigned > 0)
    if not alive.any():
        return []

    idx = np.flatnonzero(alive)
    idx = idx[np.lexsort((-n_assigned[idx], total[idx]))]

    hyps, seen = [], set()
    for h in idx:
        key = labels[h].tobytes()
        if key in seen:
            continue
        seen.add(key)
        hyps.append({"labels": labels[h], "cost": float(total[h]),
                     "n_assigned": int(n_assigned[h])})
        if len(hyps) >= topk:
            break
    return hyps


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class MatchResult:
    ok: bool
    model_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    channel_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    uv_left: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    uv_right: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.float64))
    w_left: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    w_right: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float64))
    rms_left: float = float("inf")
    rms_right: float = float("inf")
    delta: float = 0.0
    reason: str = ""

    @property
    def n(self) -> int:
        return len(self.model_idx)


# --------------------------------------------------------------------------- #

class StereoRingMatcher:
    """
    Parameters
    ----------
    model_ring_xy      (M, 2) hole coordinates in the face plane, relative to
                       the face centre. Order = model/channel index order.
    gate_deg           max whitened-angle residual for a detection->slot pair.
                       Generous is fine: the DP's ordering constraint plus the
                       homography re-scoring do the real discrimination.
    skip_deg           penalty for leaving a detection unassigned.
    topk               number of DP hypotheses re-scored by homography.
    temporal_weight    weight on continuity with the previous frame's spin.
    max_rms_px         reject the frame if the best labelling still cannot be
                       explained by a plane homography to this accuracy.
    min_points         minimum shared points required to emit a match.
    min_axis_ratio     reject views more foreshortened than this.
    arbitrate_topk / tie_margin
                       PnP arbitration: when the top two hypotheses are within
                       `tie_margin`, up to `arbitrate_topk` of them are scored
                       by the stereo PnP scorer.
    polish_rounds      max runner-up-peak substitution rounds per view.
    """

    def __init__(
        self,
        model_ring_xy: np.ndarray,
        gate_deg: float = 30.0,
        skip_deg: float = 42.0,
        topk: int = 6,
        temporal_weight: float = 0.6,
        angle_weight: float = 3.0,
        missing_penalty: float = 0.35,
        max_rms_px: float = 6.0,
        min_points: int = 5,
        min_axis_ratio: float = 0.10,
        arbitrate_topk: int = 3,
        tie_margin: float = 0.75,
        polish_min_gain_px: float = 0.15,
        polish_rounds: int = 1,
        max_delta_rate: float = np.deg2rad(25.0),
        ransac_iters: int = 32,
    ):
        self.model_xy = np.asarray(model_ring_xy, np.float64)
        # The face centre lies on the same plane, so it is a free extra
        # constraint for the homography test.
        self.model_xy_aug = np.vstack([self.model_xy, [[0.0, 0.0]]])
        self._center_slot = len(self.model_xy)
        self.model_ang = np.arctan2(self.model_xy[:, 1], self.model_xy[:, 0])
        self.gate = np.deg2rad(gate_deg)
        self.skip_cost = np.deg2rad(skip_deg)
        self.topk = int(topk)
        self.temporal_weight = float(temporal_weight)
        self.angle_weight = float(angle_weight)
        self.missing_penalty = float(missing_penalty)
        self.max_rms_px = float(max_rms_px)
        self.min_points = int(min_points)
        self.min_axis_ratio = float(min_axis_ratio)
        self.arbitrate_topk = int(arbitrate_topk)
        self.tie_margin = float(tie_margin)
        self.polish_min_gain_px = float(polish_min_gain_px)
        self.polish_rounds = int(polish_rounds)
        self.max_delta_rate = float(max_delta_rate)
        self.ransac_iters = int(ransac_iters)

        self._rng = np.random.default_rng(0)
        self.prev_delta = None
        self.prev_rate = 0.0
        self._misses = 0

    # ------------------------------------------------------------------ #
    def reset(self):
        self.prev_delta = None
        self.prev_rate = 0.0
        self._misses = 0

    def commit(self, res: MatchResult):
        """Call after the frame has SURVIVED PnP. Keeping the temporal state
        conditional on downstream success stops a bad frame from poisoning
        the prior for the frames that follow it."""
        if not res.ok:
            self._misses += 1
            if self._misses > 5:
                self.reset()
            return
        if self.prev_delta is not None:
            rate = float(wrap_pi(res.delta - self.prev_delta))
            self.prev_rate = np.clip(0.6 * self.prev_rate + 0.4 * rate,
                                      -self.max_delta_rate, self.max_delta_rate)
        self.prev_delta = float(res.delta)
        self._misses = 0

    # ------------------------------------------------------------------ #
    def __call__(self, det, pose_scorer=None) -> MatchResult:
        """
        det : anything exposing .coords (2,K,2), .conf (2,K), .sigma (2,K),
              .valid (2,K), .center (2,2) and .cand_coords (2,K,C,2).
              See heatmap_processing.RingDetections.
        pose_scorer : optional callable(uv_left, uv_right, model_idx) -> float
              (lower better, e.g. stereo PnP reprojection error). Consulted
              only when the top two candidates are within `tie_margin` of
              each other.
        """
        coords = np.asarray(det.coords, np.float64)
        conf = np.asarray(det.conf, np.float64)
        sigma = np.asarray(det.sigma, np.float64)
        valid = np.asarray(det.valid, bool)
        center = np.asarray(det.center, np.float64)

        shared = valid[0] & valid[1]
        ch = np.where(shared)[0]
        if len(ch) < self.min_points:
            return MatchResult(ok=False, reason=f"only {len(ch)} channels in both views")

        ptsL, ptsR = coords[0][ch], coords[1][ch]
        wL = conf[0][ch] / np.maximum(sigma[0][ch], 0.25)
        wR = conf[1][ch] / np.maximum(sigma[1][ch], 0.25)

        cL, TL, _ = robust_whitening(ptsL, center[0], self.ransac_iters, rng=self._rng)
        cR, TR, _ = robust_whitening(ptsR, center[1], self.ransac_iters, rng=self._rng)
        angL = whitened_angles(ptsL, cL, TL)
        angR = whitened_angles(ptsR, cR, TR)
        ratio = min(_axis_ratio(TL), _axis_ratio(TR))
        if self.min_axis_ratio > 0 and ratio < self.min_axis_ratio:
            return MatchResult(ok=False, reason=f"view too close to edge-on (ellipse axis ratio "
                                                f"{ratio:.3f} < {self.min_axis_ratio:.3f})")

        order = np.argsort(angL)
        aL, aR = angL[order], angR[order]
        hyps = cyclic_match(self.model_ang, aL, aR, self.gate, self.skip_cost, self.topk)
        if not hyps:
            return MatchResult(ok=False, reason="no cyclic-order-consistent labelling")
        scored = self._score(hyps, aL, ptsL, ptsR, wL, wR, order, center, len(ch))
        if not scored:
            return MatchResult(ok=False, reason="no labelling explainable by a homography")

        best = self._arbitrate(scored, pose_scorer, ch, order, ptsL, ptsR, wL, wR)
        res = self._assemble(best, ch, order, ptsL, ptsR, wL, wR)
        if not res.ok:
            return res
        res = self._polish(res, det)

        worst = max(res.rms_left, res.rms_right)
        if worst > self.max_rms_px:
            return MatchResult(ok=False, delta=res.delta,
                               reason=f"homography rms {worst:.2f}px exceeds {self.max_rms_px:.2f}px")
        return res

    # ------------------------------------------------------------------ #
    def _score(self, hyps, aL, ptsL, ptsR, wL, wR, order, center, n_ch):
        """Homography re-scoring of the DP survivors, plus the temporal term."""
        scored = []
        pL, pR = ptsL[order], ptsR[order]
        qL, qR = wL[order], wR[order]
        for h in hyps:
            lab = h["labels"]
            rmsL = self._hfit(pL, lab, qL, center[0])
            rmsR = self._hfit(pR, lab, qR, center[1])
            if not np.isfinite(rmsL) or not np.isfinite(rmsR):
                continue
            n_ass = h["n_assigned"]
            delta = self._delta_of(aL, lab)
            score = 0.5 * (rmsL + rmsR)
            score += self.angle_weight * np.degrees(h["cost"] / max(n_ass, 1)) * 0.1
            score += self.missing_penalty * (n_ch - n_ass)
            score += self._temporal_penalty(delta)
            scored.append(dict(h=h, rmsL=rmsL, rmsR=rmsR, delta=delta, score=score))
        scored.sort(key=lambda d: d["score"])
        return scored

    def _arbitrate(self, scored, pose_scorer, ch, order, ptsL, ptsR, wL, wR):
        """
        Geometric tie-break. A PnP scorer is a stronger test than the
        homography, but running it on every frame hurts on continuous
        sequences (it overrules the temporal term exactly where continuity is
        the more reliable evidence), so it is consulted only when the top two
        hypotheses are within `tie_margin`.
        """
        best = scored[0]
        if pose_scorer is None:
            return best
        if not (len(scored) > 1 and (scored[1]["score"] - scored[0]["score"]) < self.tie_margin):
            return best

        tied = [x for x in scored
                if x["score"] - scored[0]["score"] < self.tie_margin][:self.arbitrate_topk]
        costs = []
        for s in tied:
            r = self._assemble(s, ch, order, ptsL, ptsR, wL, wR)
            if not r.ok:
                costs.append(float("inf"))
                continue
            try:
                costs.append(float(pose_scorer(r.uv_left, r.uv_right, r.model_idx)))
            except Exception:
                costs.append(float("inf"))
        if costs and np.isfinite(min(costs)):
            return tied[int(np.argmin(costs))]
        return best

    def _hfit(self, uv, labels, w, center_uv):
        lab = np.r_[labels, self._center_slot]
        uva = np.vstack([uv, np.asarray(center_uv, np.float64).reshape(1, 2)])
        wa = np.r_[w, np.median(w[labels >= 0]) if (labels >= 0).any() else 1.0]
        return homography_fit(self.model_xy_aug, uva, lab, wa)

    def _delta_of(self, ang_sorted, labels_sorted) -> float:
        """Circular mean of (whitened detection angle - model angle) over the
        assigned points. A continuous, viewpoint-stable proxy for the object's
        spin, used only as a temporal prior -- the real pose comes from PnP."""
        sel = labels_sorted >= 0
        if not sel.any():
            return 0.0
        d = wrap_pi(ang_sorted[sel] - self.model_ang[labels_sorted[sel]])
        return float(np.arctan2(np.sin(d).mean(), np.cos(d).mean()))

    def _temporal_penalty(self, delta: float) -> float:
        if self.prev_delta is None:
            return 0.0
        pred = self.prev_delta + self.prev_rate
        return float(self.temporal_weight * np.degrees(abs(wrap_pi(delta - pred))) * 0.05)

    def _assemble(self, s, ch, order, ptsL, ptsR, wL, wR) -> MatchResult:
        lab_sorted = s["h"]["labels"]
        sel = lab_sorted >= 0
        if int(sel.sum()) < self.min_points:
            return MatchResult(ok=False, reason="too few assigned after labelling")

        model_idx = lab_sorted[sel]
        pos = order[sel]
        srt = np.argsort(model_idx)
        return MatchResult(
            ok=True,
            model_idx=model_idx[srt].astype(np.int64),
            channel_idx=ch[pos][srt].astype(np.int64),
            uv_left=ptsL[pos][srt],
            uv_right=ptsR[pos][srt],
            w_left=wL[pos][srt],
            w_right=wR[pos][srt],
            rms_left=float(s["rmsL"]),
            rms_right=float(s["rmsR"]),
            delta=float(s["delta"]),
        )

    # ------------------------------------------------------------------ #
    def _rms_aug(self, uv, model_idx, w, center_uv) -> np.ndarray:
        """
        Weighted homography rms for one or many candidate point sets, with the
        face centre appended as the free extra coplanar constraint -- the same
        quantity `_hfit` scores hypotheses with.
        """
        uv = np.asarray(uv, np.float64)
        if uv.ndim == 2:
            uv = uv[None]
        B = len(uv)
        mp = np.vstack([self.model_xy[model_idx], [[0.0, 0.0]]])
        wa = np.r_[w, np.median(w) if len(w) else 1.0]
        ctr = np.broadcast_to(np.asarray(center_uv, np.float64).reshape(1, 1, 2), (B, 1, 2))
        return dlt_rms_batch(mp, np.concatenate([uv, ctr], axis=1), wa)

    def _polish(self, res: MatchResult, det) -> MatchResult:
        """
        Try each channel's alternative heat-map peaks and keep whichever best
        fits the plane homography. Recovers exactly the case where the network
        is unsure, so the correct hole ends up as the runner-up peak instead of
        the winner. Accept the swap that most reduces the refitted
        reprojection rms, repeat up to `polish_rounds` times, stop when
        nothing gains more than `polish_min_gain_px`.
        """
        cand = getattr(det, "cand_coords", None)
        if cand is None:
            return res
        cand = np.asarray(cand, np.float64)
        if cand.ndim != 4 or cand.shape[2] < 2 or res.n < 4:
            return res

        n = res.n
        C = cand.shape[2] - 1
        centre = np.asarray(det.center, np.float64)
        rows = np.arange(n)

        for view in (0, 1):
            uv = res.uv_left if view == 0 else res.uv_right
            w = res.w_left if view == 0 else res.w_right
            alt = cand[view, res.channel_idx, 1:, :]
            base = float(self._rms_aug(uv, res.model_idx, w, centre[view])[0])
            if not np.isfinite(base):
                continue
            for _ in range(self.polish_rounds):
                trials = np.repeat(uv[None], n * C, axis=0).reshape(n, C, n, 2)
                trials[rows, :, rows, :] = alt
                rms = self._rms_aug(trials.reshape(n * C, n, 2), res.model_idx,
                                     w, centre[view])
                j = int(np.argmin(rms))
                if not (rms[j] < base - self.polish_min_gain_px):
                    break
                pi, ci = divmod(j, C)
                if np.allclose(alt[pi, ci], uv[pi]):
                    break
                uv[pi] = alt[pi, ci]
                base = float(rms[j])
            if view == 0:
                res.rms_left = base
            else:
                res.rms_right = base
        return res
