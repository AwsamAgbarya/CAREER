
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
6. Optionally swap in a channel's runner-up heat-map peak if that lowers the
   reprojection error -- when the network is unsure the right hole is often
   the second peak, and throwing the channel away loses information you
   already have.
7. Optionally down-weight tightly-clustered hole pairs before the points
   leave the matcher, so a pair that contributes one constraint does not
   enter PnP carrying the weight of two.

The output is a SHARED model-index set with the matching 2D points from both
views, so "filter the same ones on the left and the right" is structural
rather than something enforced afterwards by an intersection of keep-masks.

What was removed, and why
--------------------------
This is a de-cluttered version of the matcher. Two mechanisms were removed
entirely rather than just disabled, based on the ablation study:

* Handedness / mirror search. The object's front-facing direction is a
  mandatory external input to this pipeline (it is never inferred), so the
  viewing chirality is known a priori and cannot flip -- there is no mirror
  hypothesis to disambiguate. Ablating it (`handedness:off`,
  `handedness:never-lock`) changed nothing on real data, which is the
  expected result of a guard against a situation that structurally cannot
  occur here, not evidence that chirality checking is generally useless.
  Removing it halves the spin-hypothesis search space in `cyclic_match`.
* The "drop" and "static" adjacent-pair pruning modes. Both changed the
  denominator of the labelling-accuracy metric (fewer points are scored),
  which makes the accuracy numbers look better while the actual pose
  (rotation median and p95) got slightly *worse*. Keeping them around
  invites exactly the kind of metric artifact a reviewer will catch.
  "downweight" is kept: it changes no labelling decision, costs about
  0.1 ms/frame, and is the statistically correct handling of two
  correlated-error observations (see `find_angular_clusters`).

Two mechanisms are kept even though they never fired on this test set,
because "never fired" here means "the data was never hard enough", not
"the mechanism is unreachable": `min_axis_ratio` (extreme-obliquity guard)
and `max_rms_px` (last-resort homography residual gate). Both cost a single
comparison per frame. See the paper notes in the ablation report before
citing either as a demonstrated contribution on this dataset.

Instrumentation
----------------
`StereoRingMatcher.prof` is a `MatcherProfiler`: per-stage wall clock plus
firing rates for the remaining optional mechanisms (runner-up swap, PnP
arbitration, the axis-ratio gate). It is off by default; construct with
`profile=True` or set `matcher.prof.enabled`. `LabellingEvaluator` scores
labelling accuracy against ground truth and tabulates rejection reasons; it
is evaluation-mode only and never touched on the production path.
"""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * np.pi


def wrap_pi(x):
    """Wrap angle(s) (radians) into (-pi, pi]."""
    x = np.asarray(x, dtype=np.float64)
    return (x + np.pi) % TWO_PI - np.pi


class Reason:
    """
    Stable machine-readable rejection codes.

    `MatchResult.reason` keeps the human-readable sentence (with the numbers
    in it); `MatchResult.reason_code` is one of these, so failure analysis is
    a `Counter` over a fixed vocabulary instead of a regex over prose.
    """
    OK = "ok"
    FEW_CHANNELS = "few_shared_channels"
    EDGE_ON = "edge_on_view"
    NO_CYCLIC = "no_cyclic_labelling"
    NO_HOMOGRAPHY = "no_homography_explains_it"
    FEW_ASSIGNED = "too_few_assigned"
    FEW_AFTER_PRUNE = "too_few_after_prune"
    RMS = "rms_above_max"

    ALL = (OK, FEW_CHANNELS, EDGE_ON, NO_CYCLIC, NO_HOMOGRAPHY,
           FEW_ASSIGNED, FEW_AFTER_PRUNE, RMS)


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
    """
    Fit a general conic to `pts`, batched over any leading dimensions:
    (..., K, 2) -> (..., 6). Uses the right null vector of the design matrix,
    so `full_matrices=True` is required.
    """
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
    over minimal 5-point subsets, then refit on the consensus set.

    KEEP, but read this before citing it as a demonstrated contribution: on
    the real test set (9.66/10 clean detections per frame), `whiten:no-RANSAC`
    (direct conic on all points, no consensus step) scores within noise of
    this. RANSAC's value here is not outlier rejection -- there are almost no
    outliers to reject -- it is protecting against an occasional ill
    conditioned 5-point sample producing a degenerate conic; `ransac:8`
    (8 iterations instead of 32) measurably hurts, because fewer draws lower
    the odds of finding one well-conditioned sample. Keep the mechanism, but
    report it as an untested-on-this-data safeguard for noisier real
    detections, not as a proven accuracy gain.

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
    """
    Minor/major axis ratio of the fitted ellipse. T maps the ellipse onto the
    unit circle, so its eigenvalues are the reciprocal semi-axes and the ratio
    falls straight out. ~1.0 head on, ~0.0 edge on.
    """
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

    Every hypothesis is scored in a single stacked SVD instead of one solve
    each -- this is what keeps the runner-up peak search exhaustive.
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
    is the only combinatorial unknown -- the viewing handedness is NOT
    searched here, because the object's front-facing direction is a
    mandatory external input to this pipeline and fixes the traversal
    direction a priori. Every rotation of the model sequence is tried; that
    is necessary because the DP itself is a linear (non-wraparound)
    alignment, so rolling the seam guarantees the true cyclic-consistent
    alignment is found regardless of where it falls.

    NOT gated by the temporal prior: a hard temporal window was tried and
    removed (the ring is close enough to rotationally symmetric that a
    spin-shifted labelling reprojects almost as well as the correct one, so
    a hard window can lock in a wrong labelling with no signal to detect it).
    Temporal continuity is applied as a soft prior in `_temporal_penalty`.

    Returns (hyps, n_enumerated, n_searched), where each hypothesis dict has:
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
        return [], 0, 0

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
        return [], int(len(sel)), int(len(sel))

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
    return hyps, int(len(sel)), int(len(sel))


# --------------------------------------------------------------------------- #
# adjacent-hole clustering
# --------------------------------------------------------------------------- #

def find_angular_clusters(model_ang: np.ndarray, sep_rad: float):
    """
    Group model slots whose angular neighbours are closer than `sep_rad` into
    clusters. A 10-hole ring built from 7 slots with 3 of them doubled comes
    back as 3 clusters of 2 and 4 singletons.

    Returns a list of lists of model indices, each in increasing-angle order,
    covering every slot exactly once.
    """
    model_ang = np.asarray(model_ang, np.float64)
    n = len(model_ang)
    if n < 2:
        return [[i] for i in range(n)]
    order = np.argsort(model_ang)
    a = model_ang[order]
    gaps = np.diff(np.concatenate([a, [a[0] + TWO_PI]]))
    close = gaps < sep_rad
    if close.all():
        return [[int(i)] for i in range(n)]
    start = int(np.flatnonzero(~close)[0]) + 1
    clusters, cur = [], [int(order[start % n])]
    for step in range(1, n):
        i = (start + step - 1) % n
        j = (start + step) % n
        if close[i]:
            cur.append(int(order[j]))
        else:
            clusters.append(cur)
            cur = [int(order[j])]
    clusters.append(cur)
    return clusters


# --------------------------------------------------------------------------- #
# profiling / firing rates
# --------------------------------------------------------------------------- #

class MatcherProfiler:
    """
    Per-stage wall clock plus firing rates for the optional mechanisms that
    remain in the matcher. Counters are plain integer increments and always
    on; the stage timers are gated by `enabled` so the production path pays
    nothing.

    The point of the firing rates is to answer "does this mechanism ever
    actually do anything, and when it does, does it help?" -- a stage that
    costs time and fires on 0% of frames is not a safeguard, it is dead code.
    """

    STAGES = ("whiten", "enumerate", "score", "arbitrate", "polish", "prune", "total")

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self.t = {k: 0.0 for k in self.STAGES}
        self.c = {k: 0 for k in self.STAGES}
        self.frames = 0
        self.frames_ok = 0
        self.reasons = Counter()

        self.axis_ratios = []
        self.axis_gate_fired = 0

        self.hyp_enumerated = 0
        self.hyp_searched = 0

        self.arb_close_frames = 0
        self.arb_frames = 0
        self.arb_changed = 0
        self.arb_candidates = 0

        self.polish_frames = 0
        self.polish_fired_frames = 0
        self.polish_channels = 0
        self.polish_gains = []

        self.prune_frames = 0
        self.prune_fired_frames = 0

        self.n_points = []

    @contextmanager
    def stage(self, name: str):
        if not self.enabled:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.t[name] += time.perf_counter() - t0
            self.c[name] += 1

    # ---------------------------------------------------------------- report
    def report(self, stream=None) -> str:
        f = max(self.frames, 1)
        L = []
        add = L.append
        add("=== StereoRingMatcher profile ===")
        add(f"frames: {self.frames} matched: {self.frames_ok} "
            f"({100.0 * self.frames_ok / f:.1f}%)")

        if self.enabled and self.c.get("total"):
            add("")
            add("-- stage timing (mean ms per frame it ran) --")
            tot = self.t.get("total", 0.0)
            for k in self.STAGES:
                if not self.c[k]:
                    continue
                share = 100.0 * self.t[k] / tot if tot > 0 and k != "total" else 100.0
                add(f"  {k:<12s} {self.t[k] / self.c[k] * 1e3:7.3f} ms "
                    f"(n={self.c[k]:5d}, {share:5.1f}%)")

        add("")
        add("-- rejection breakdown --")
        for code in Reason.ALL:
            if code == Reason.OK:
                continue
            k = self.reasons.get(code, 0)
            if k:
                add(f"  {code:<26s} {k:5d} ({100.0 * k / f:5.1f}%)")
        other = {k: v for k, v in self.reasons.items() if k not in Reason.ALL}
        for k, v in sorted(other.items(), key=lambda kv: -kv[1]):
            add(f"  {k:<26s} {v:5d} ({100.0 * v / f:5.1f}%) [uncoded]")
        if not self.reasons:
            add("  (none)")

        add("")
        add("-- firing rates --")
        if self.axis_ratios:
            ar = np.asarray(self.axis_ratios)
            add(f"  min_axis_ratio gate : fired {self.axis_gate_fired}/{self.frames} "
                f"({100.0 * self.axis_gate_fired / f:.2f}%)")
            add(f"  observed axis ratio: min={ar.min():.3f} p1={np.percentile(ar, 1):.3f} "
                f"p50={np.percentile(ar, 50):.3f} max={ar.max():.3f}")
        if self.hyp_enumerated:
            add(f"  spin hypotheses     : {self.hyp_enumerated / f:.0f} enumerated per frame")
        add(f"  PnP arbitration     : ran on {self.arb_frames}/{self.frames} frames "
            f"({100.0 * self.arb_frames / f:.1f}%)")
        add(f"  changed the winner {self.arb_changed}/{max(self.arb_frames, 1)} "
            f"({100.0 * self.arb_changed / max(self.arb_frames, 1):.1f}% of runs), "
            f"{self.arb_candidates} PnP solves total")
        if self.polish_frames:
            g = np.asarray(self.polish_gains) if self.polish_gains else np.zeros(0)
            add(f"  runner-up swap      : fired on {self.polish_fired_frames}/{self.polish_frames} "
                f"frames ({100.0 * self.polish_fired_frames / max(self.polish_frames, 1):.1f}%), "
                f"{self.polish_channels} channels swapped")
            if g.size:
                add(f"    mean rms gain when it fires: {g.mean():.3f} px "
                    f"(median {np.median(g):.3f}, max {g.max():.3f})")
        if self.prune_frames:
            add(f"  adjacent-pair downweight : fired on {self.prune_fired_frames}/{self.prune_frames} frames")
        if self.n_points:
            npts = np.asarray(self.n_points)
            add(f"  points emitted      : mean {npts.mean():.2f} min {npts.min()} max {npts.max()}")

        text = "\n".join(L)
        if stream is None:
            print(text)
        else:
            stream.write(text + "\n")
        return text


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
    score: float = float("inf")
    delta: float = 0.0
    axis_ratio: float = 1.0
    reason: str = ""
    reason_code: str = ""
    # audit trail for the optional mechanisms
    dropped_model_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    n_swapped: int = 0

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
                       6 already matches the accuracy of re-scoring 10 on the
                       real test set; re-scoring only 3 measurably loses.
    temporal_weight    weight on continuity with the previous frame's spin.
    max_rms_px         reject the frame if the best labelling still cannot be
                       explained by a plane homography to this accuracy. Cheap
                       last-resort guard; did not fire on the real test set.
    min_points         minimum shared points required to emit a match.
    min_axis_ratio     reject views more foreshortened than this. On the real
                       test set the observed axis ratio never went below
                       0.203, so the historical default of 0.10 never fires.
                       `prof.report()` prints the observed distribution so the
                       threshold can be set from data before it is claimed as
                       tuned.
    polish_rounds      max runner-up-peak substitution rounds. 1 round already
                       matches 3 and 5 rounds on the real test set; kept low
                       by default.

    Adjacent-hole handling (see `prune_adjacent`)
    ---------------------------------------------
    Two holes a few degrees apart contribute nearly the same geometric
    constraint, and their heat-map localisation errors are correlated because
    they share receptive field. Treating them as two independent observations
    over-weights that part of the ring.

    "off"         emit everything (default; unchanged behaviour).
    "downweight"  halve the weight of each member of a k-cluster (1/k).
                  Statistically the right correction, changes no labelling
                  decision, and costs about 0.1 ms/frame.

    ("drop" and "static" thinning modes were removed: on the real test set
    both improved the labelling-accuracy metric only by shrinking its
    denominator -- the surviving points were easier by construction -- while
    the actual rotation error got slightly worse. Don't reintroduce them
    without also reporting pose error on the thinned point set, not just
    labelling accuracy.)

    Handedness / mirror search was removed entirely: the object's
    front-facing direction is a mandatory external input to this pipeline,
    so the viewing chirality is known a priori and there is no mirror
    hypothesis to search or reject.

    Pruning happens AFTER labelling, never before: the close pairs are what
    make the ring's angular signature asymmetric, and removing them up front
    would make the ring harder to label, not easier. Nothing is dropped if it
    would take the point count below `min_points_after_prune`.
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
        polish_candidates: bool = True,
        polish_min_gain_px: float = 0.15,
        polish_rounds: int = 1,
        max_delta_rate: float = np.deg2rad(25.0),
        prune_adjacent: str = "off",
        adjacent_sep_deg: float = 25.0,
        adjacent_pairs=None,
        min_points_after_prune: int = 5,
        ransac_iters: int = 32,
        profile: bool = False,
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
        self.polish_candidates = bool(polish_candidates)
        self.polish_min_gain_px = float(polish_min_gain_px)
        self.polish_rounds = int(polish_rounds)
        self.max_delta_rate = float(max_delta_rate)
        self.ransac_iters = int(ransac_iters)

        if prune_adjacent not in ("off", "downweight"):
            raise ValueError(f"unknown prune_adjacent={prune_adjacent!r} "
                              f"('drop'/'static' were removed, see class docstring)")
        self.prune_adjacent = prune_adjacent
        self.min_points_after_prune = int(min_points_after_prune)
        if adjacent_pairs is not None:
            self.clusters = [list(map(int, g)) for g in adjacent_pairs]
            covered = {i for g in self.clusters for i in g}
            self.clusters += [[i] for i in range(len(self.model_xy)) if i not in covered]
        else:
            self.clusters = find_angular_clusters(self.model_ang,
                                                    np.deg2rad(adjacent_sep_deg))
        self._cluster_of = np.arange(len(self.model_xy))
        self._cluster_size = np.ones(len(self.model_xy))
        for gi, g in enumerate(self.clusters):
            for i in g:
                self._cluster_of[i] = gi
                self._cluster_size[i] = len(g)

        self.prof = MatcherProfiler(enabled=profile)
        self._rng = np.random.default_rng(0)

        self.prev_delta = None
        self.prev_rate = 0.0
        self._misses = 0

    # ------------------------------------------------------------------ #
    @property
    def multiplicity(self) -> np.ndarray:
        """Per model index, the size of its angular cluster (1 = isolated)."""
        return self._cluster_size.copy()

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
    def _fail(self, code: str, reason: str, **kw) -> MatchResult:
        self.prof.reasons[code] += 1
        return MatchResult(ok=False, reason=reason, reason_code=code, **kw)

    def __call__(self, det, pose_scorer=None) -> MatchResult:
        """
        det : anything exposing .coords (2,K,2), .conf (2,K), .sigma (2,K),
              .valid (2,K), .center (2,2) and optionally .cand_coords /
              .cand_conf. See heatmap_processing.RingDetections.
        pose_scorer : optional callable(uv_left, uv_right, model_idx) -> float
              (lower better, e.g. stereo PnP reprojection error). Consulted
              only when the top two candidates are within `tie_margin` of
              each other.
        """
        prof = self.prof
        prof.frames += 1
        with prof.stage("total"):
            res = self._match(det, pose_scorer)
        if res.ok:
            prof.frames_ok += 1
            prof.reasons[Reason.OK] += 1
            prof.n_points.append(res.n)
        return res

    def _match(self, det, pose_scorer) -> MatchResult:
        prof = self.prof
        coords = np.asarray(det.coords, np.float64)
        conf = np.asarray(det.conf, np.float64)
        sigma = np.asarray(det.sigma, np.float64)
        valid = np.asarray(det.valid, bool)
        center = np.asarray(det.center, np.float64)

        shared = valid[0] & valid[1]
        ch = np.where(shared)[0]
        if len(ch) < self.min_points:
            return self._fail(Reason.FEW_CHANNELS,
                               f"only {len(ch)} channels in both views")

        ptsL, ptsR = coords[0][ch], coords[1][ch]
        wL = conf[0][ch] / np.maximum(sigma[0][ch], 0.25)
        wR = conf[1][ch] / np.maximum(sigma[1][ch], 0.25)

        with prof.stage("whiten"):
            cL, TL, _ = robust_whitening(ptsL, center[0], self.ransac_iters, rng=self._rng)
            cR, TR, _ = robust_whitening(ptsR, center[1], self.ransac_iters, rng=self._rng)
            angL = whitened_angles(ptsL, cL, TL)
            angR = whitened_angles(ptsR, cR, TR)
            ratio = min(_axis_ratio(TL), _axis_ratio(TR))

        prof.axis_ratios.append(ratio)
        if self.min_axis_ratio > 0 and ratio < self.min_axis_ratio:
            prof.axis_gate_fired += 1
            return self._fail(Reason.EDGE_ON,
                               f"view too close to edge-on (ellipse axis ratio "
                               f"{ratio:.3f} < {self.min_axis_ratio:.3f})",
                               axis_ratio=ratio)

        order = np.argsort(angL)
        aL, aR = angL[order], angR[order]

        with prof.stage("enumerate"):
            hyps, n_all, n_run = cyclic_match(
                self.model_ang, aL, aR, self.gate, self.skip_cost, self.topk)
            prof.hyp_enumerated += n_all
            prof.hyp_searched += n_run

        with prof.stage("score"):
            scored = self._score(hyps, aL, ptsL, ptsR, wL, wR, order, center,
                                  len(ch), ratio)

        if not hyps:
            return self._fail(Reason.NO_CYCLIC, "no cyclic-order-consistent labelling")
        if not scored:
            return self._fail(Reason.NO_HOMOGRAPHY,
                               "no labelling explainable by a homography")

        best = scored[0]

        with prof.stage("arbitrate"):
            best = self._arbitrate(scored, best, pose_scorer, ch, order,
                                    ptsL, ptsR, wL, wR)

        res = self._assemble(best, ch, order, ptsL, ptsR, wL, wR)
        if not res.ok:
            self.prof.reasons[res.reason_code] += 1
            return res

        if self.polish_candidates:
            with prof.stage("polish"):
                res = self._polish(res, det)

        worst = max(res.rms_left, res.rms_right)
        if worst > self.max_rms_px:
            return self._fail(Reason.RMS, f"homography rms {worst:.2f}px exceeds "
                                          f"{self.max_rms_px:.2f}px", delta=res.delta)

        if self.prune_adjacent != "off":
            with prof.stage("prune"):
                res = self._prune(res)
            if not res.ok:
                self.prof.reasons[res.reason_code] += 1
                return res
        return res

    # ------------------------------------------------------------------ #
    def _score(self, hyps, aL, ptsL, ptsR, wL, wR, order, center, n_ch, ratio):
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
            scored.append(dict(h=h, rmsL=rmsL, rmsR=rmsR, delta=delta, score=score,
                                axis_ratio=ratio))
        scored.sort(key=lambda d: d["score"])
        return scored

    # ------------------------------------------------------------------ #
    def _arbitrate(self, scored, best, pose_scorer, ch, order, ptsL, ptsR, wL, wR):
        """
        Real geometric arbitration, used only as a tie-break. A PnP scorer is
        a stronger test than the homography (6 DoF and a real camera model vs
        8 DoF), but running it on every frame HURTS on continuous sequences:
        it overrules the temporal continuity term on frames where the two
        labellings are genuinely near-degenerate, and near-degenerate is
        exactly when continuity is the more reliable evidence. So it is
        consulted only when the top two hypotheses are within `tie_margin`.
        """
        prof = self.prof
        if pose_scorer is None:
            return best
        close = len(scored) > 1 and (scored[1]["score"] - scored[0]["score"]) < self.tie_margin
        prof.arb_close_frames += int(close)
        if not close:
            return best
        prof.arb_frames += 1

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
        prof.arb_candidates += len(costs)
        if costs and np.isfinite(min(costs)):
            win = tied[int(np.argmin(costs))]
            if win is not best:
                prof.arb_changed += 1
            return win
        return best

    # ------------------------------------------------------------------ #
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
            return MatchResult(ok=False, reason="too few assigned after labelling",
                                reason_code=Reason.FEW_ASSIGNED)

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
            score=float(s["score"]),
            delta=float(s["delta"]),
            axis_ratio=float(s.get("axis_ratio", 1.0)),
            reason_code=Reason.OK,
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
        prof = self.prof
        prof.polish_frames += 1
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
        total_swapped = 0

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
                prof.polish_gains.append(base - float(rms[j]))
                base = float(rms[j])
                total_swapped += 1
            if view == 0:
                res.rms_left = base
            else:
                res.rms_right = base

        res.n_swapped = total_swapped
        prof.polish_channels += total_swapped
        prof.polish_fired_frames += int(total_swapped > 0)
        return res

    # ------------------------------------------------------------------ #
    def _prune(self, res: MatchResult) -> MatchResult:
        """
        Down-weight tightly-clustered holes. Runs on the FINAL shared
        labelling, so whatever is reweighted is reweighted in both views by
        construction. Only "downweight" remains: it changes no labelling
        decision (no points are dropped), so `res.rms_left/right` do not need
        to be refit.
        """
        prof = self.prof
        prof.prune_frames += 1
        if res.n == 0:
            return res
        cl = self._cluster_of[res.model_idx]
        uniq, inv, counts = np.unique(cl, return_inverse=True, return_counts=True)
        if (counts == 1).all():
            return res

        scale = 1.0 / counts[inv]
        res.w_left = res.w_left * scale
        res.w_right = res.w_right * scale
        prof.prune_fired_frames += 1
        return res

    # ------------------------------------------------------------------ #
    def plot(self, match: MatchResult, output_path: str = None, figsize=(11, 5.2)):
        """
        Side-by-side left/right debug view of a ring-matching result:
        matched detections (blue, labelled by model index and joined in TRUE
        cyclic order) versus the model ring reprojected through the per-view
        homography fitted to the winning labelling (orange dashed, with any
        unmatched model slots marked).

        COST: roughly 6x the entire matcher. Never call inside a timed or
        production path.
        """
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (axL, axR) = plt.subplots(1, 2, figsize=figsize)

        if not match.ok or match.n == 0:
            for ax, name in ((axL, "left"), (axR, "right")):
                ax.set_title(f"{name}: NO MATCH", fontsize=10)
                ax.text(0.5, 0.5, f"reason:\n{match.reason or '(unknown)'}",
                        ha="center", va="center", wrap=True, fontsize=10,
                        transform=ax.transAxes, color="crimson")
                ax.set_xticks([]); ax.set_yticks([])
            fig.suptitle("Ring match FAILED", color="crimson")
            fig.tight_layout()
            if output_path:
                fig.savefig(output_path, dpi=140)
            plt.close(fig)
            return fig

        HL = _dlt_homography(self.model_xy[match.model_idx], match.uv_left, match.w_left)
        HR = _dlt_homography(self.model_xy[match.model_idx], match.uv_right, match.w_right)

        _plot_ring_view(axL, match, self.model_xy, self.model_ang, match.uv_left,
                         f"LEFT rms={match.rms_left:.2f}px n={match.n}", HL)
        _plot_ring_view(axR, match, self.model_xy, self.model_ang, match.uv_right,
                         f"RIGHT rms={match.rms_right:.2f}px n={match.n}", HR)

        drop = (f" dropped={list(map(int, match.dropped_model_idx))}"
                if len(match.dropped_model_idx) else "")
        fig.suptitle(
            f"delta={np.degrees(match.delta):.1f} deg axis_ratio={match.axis_ratio:.2f} "
            f"score={match.score:.2f} swaps={match.n_swapped}{drop}",
            fontsize=10,
        )

        fig.tight_layout()
        if output_path:
            fig.savefig(output_path, dpi=140)
        plt.close(fig)
        return fig


def _plot_ring_view(ax, match: MatchResult, model_xy, model_ang, uv, title, H):
    ax.set_title(title, fontsize=10)
    ax.invert_yaxis()
    ax.set_aspect("equal")

    if uv is not None and len(uv):
        ax.scatter(uv[:, 0], uv[:, 1], s=45, c="tab:blue", zorder=3, label="matched detections")
        for (x, y), mi in zip(uv, match.model_idx):
            ax.annotate(str(int(mi)), (x, y), textcoords="offset points",
                        xytext=(5, 5), fontsize=8, color="tab:blue")

    cyc = np.argsort(model_ang)
    pos_of_model = {int(m): i for i, m in enumerate(match.model_idx)}
    pts_in_cyc = [uv[pos_of_model[int(slot)]] for slot in cyc if int(slot) in pos_of_model]
    pts_in_cyc = np.array(pts_in_cyc)
    if len(pts_in_cyc) >= 2:
        closed = np.vstack([pts_in_cyc, pts_in_cyc[:1]])
        ax.plot(closed[:, 0], closed[:, 1], "-", color="tab:blue", lw=1.0,
                alpha=0.6, zorder=2)

    if H is not None:
        proj_all = _apply_H(H, model_xy)
        cyc = np.argsort(model_ang)
        ring = np.vstack([proj_all[cyc], proj_all[cyc[:1]]])
        ax.plot(ring[:, 0], ring[:, 1], "--", color="tab:orange", lw=1.2,
                alpha=0.9, zorder=2, label="model reprojected via fitted H")
        ax.scatter(proj_all[:, 0], proj_all[:, 1], s=15, c="tab:orange",
                   marker="x", zorder=3)
        present = set(match.model_idx.tolist())
        for i in range(len(model_xy)):
            if i not in present:
                ax.annotate(f"{i}(missing)", proj_all[i], textcoords="offset points",
                            xytext=(5, -8), fontsize=7, color="tab:orange")

    ax.legend(fontsize=7, loc="best")


# --------------------------------------------------------------------------- #
def gt_correspondence(gt_uv_left, gt_uv_right, model_idx):
    """
    The ground-truth 2D points are produced by projecting the model in model
    index order, so their correspondence is the identity.
    """
    idx = np.asarray(model_idx, np.int64)
    return np.asarray(gt_uv_left, np.float64)[idx], np.asarray(gt_uv_right, np.float64)[idx]


# --------------------------------------------------------------------------- #
# labelling accuracy (EVALUATION MODE ONLY)
# --------------------------------------------------------------------------- #

class LabellingEvaluator:
    """
    Scores the matcher's labelling against ground truth and tabulates why
    frames were rejected. Evaluation-mode only -- nothing here runs, or needs
    to run, on the production path.

    Two different questions are answered:

    1. Per-detection accuracy: of all the individual detections the matcher
       assigned, what fraction carry the right model index?
    2. Per-frame exact accuracy: on what fraction of frames was EVERY assigned
       detection correct?

    Correctness is decided by nearest neighbour, not a pixel tolerance: scale
    free as the object moves in depth, and it targets the only error that
    matters -- a swap between two holes.

    It also reports how often the matcher overruled the network's channel
    index, and whether that was a correction or a corruption.
    """

    def __init__(self, name: str = "labelling"):
        self.name = name
        self.reset()

    def reset(self):
        self.frames = 0
        self.frames_matched = 0
        self.reasons = Counter()

        self.det_total = 0
        self.det_correct = 0
        self.frames_scored = 0
        self.frames_exact = 0
        self.frames_all_ten = 0
        self.per_frame_acc = []

        self.override_total = 0
        self.override_correct = 0
        self.agree_total = 0
        self.agree_correct = 0

        self.n_assigned = []
        self.skipped_frames = []

    # ------------------------------------------------------------------ #
    def add(self, match: MatchResult, gt_uv_left=None, gt_uv_right=None,
            frame_idx: int = None, n_model: int = None):
        """
        match   : the MatchResult for this frame.
        gt_uv_* : (M, 2) GT projections in MODEL INDEX order, in the SAME
                  (cropped) pixel frame as `match.uv_*`. Omit to record only
                  the rejection breakdown and the override rate.
        """
        self.frames += 1
        code = match.reason_code or ("ok" if match.ok else "uncoded")
        self.reasons[code] += 1
        if not match.ok:
            if frame_idx is not None:
                self.skipped_frames.append(int(frame_idx))
            return
        self.frames_matched += 1
        self.n_assigned.append(match.n)

        if gt_uv_left is None or gt_uv_right is None:
            agree = match.model_idx == match.channel_idx
            self.override_total += int((~agree).sum())
            self.agree_total += int(agree.sum())
            return

        gl = np.asarray(gt_uv_left, np.float64)
        gr = np.asarray(gt_uv_right, np.float64)

        nl = np.argmin(np.linalg.norm(match.uv_left[:, None, :] - gl[None, :, :], axis=2), axis=1)
        nr = np.argmin(np.linalg.norm(match.uv_right[:, None, :] - gr[None, :, :], axis=2), axis=1)
        correct = (nl == match.model_idx) & (nr == match.model_idx)

        self.det_total += match.n
        self.det_correct += int(correct.sum())
        self.frames_scored += 1
        self.frames_exact += int(correct.all())
        if n_model is not None:
            self.frames_all_ten += int(correct.all() and match.n == n_model)
        self.per_frame_acc.append(float(correct.mean()) if match.n else 0.0)

        agree = match.model_idx == match.channel_idx
        self.agree_total += int(agree.sum())
        self.agree_correct += int((agree & correct).sum())
        self.override_total += int((~agree).sum())
        self.override_correct += int((~agree & correct).sum())

    # ------------------------------------------------------------------ #
    def report(self, stream=None) -> str:
        f = max(self.frames, 1)
        L = [f"=== {self.name} evaluation ===",
             f"frames seen: {self.frames} matched: {self.frames_matched} "
             f"({100.0 * self.frames_matched / f:.1f}%)"]

        L.append("")
        L.append("-- rejection breakdown --")
        L.append(f"  {'reason':<28s} {'frames':>7s} {'share':>8s}")
        for code, k in sorted(self.reasons.items(), key=lambda kv: -kv[1]):
            if code == Reason.OK:
                continue
            L.append(f"  {code:<28s} {k:7d} {100.0 * k / f:7.1f}%")
        if len(self.reasons) <= 1:
            L.append("  (no rejections)")

        if self.frames_scored:
            L.append("")
            L.append("-- labelling accuracy vs ground truth --")
            L.append(f"  per-detection : {self.det_correct}/{self.det_total} "
                      f"({100.0 * self.det_correct / max(self.det_total, 1):.2f}%)")
            L.append(f"  per-frame exact (all assigned correct): "
                      f"{self.frames_exact}/{self.frames_scored} "
                      f"({100.0 * self.frames_exact / self.frames_scored:.2f}%)")
            if self.frames_all_ten:
                L.append(f"  per-frame complete+exact (all model points assigned "
                          f"AND correct): {self.frames_all_ten}/{self.frames_scored} "
                          f"({100.0 * self.frames_all_ten / self.frames_scored:.2f}%)")
            acc = np.asarray(self.per_frame_acc)
            L.append(f"  per-frame accuracy: mean {acc.mean():.4f} "
                      f"p5 {np.percentile(acc, 5):.4f} min {acc.min():.4f}")
            n = np.asarray(self.n_assigned)
            L.append(f"  points assigned : mean {n.mean():.2f} min {n.min()} max {n.max()}")

        if self.override_total or self.agree_total:
            L.append("")
            L.append("-- matcher vs heat-map channel index --")
            tot = self.override_total + self.agree_total
            L.append(f"  agreed with the channel : {self.agree_total}/{tot} "
                      f"({100.0 * self.agree_total / max(tot, 1):.2f}%)")
            L.append(f"  overrode the channel    : {self.override_total}/{tot} "
                      f"({100.0 * self.override_total / max(tot, 1):.2f}%)")
            if self.frames_scored:
                L.append(f"  of those overrides, correct: {self.override_correct}/"
                          f"{max(self.override_total, 1)} "
                          f"({100.0 * self.override_correct / max(self.override_total, 1):.2f}%)")
                L.append(f"  when it agreed, correct: {self.agree_correct}/"
                          f"{max(self.agree_total, 1)} "
                          f"({100.0 * self.agree_correct / max(self.agree_total, 1):.2f}%)")

        text = "\n".join(L)
        if stream is None:
            print(text)
        else:
            stream.write(text + "\n")
        return text