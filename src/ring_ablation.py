#!/usr/bin/env python3
"""
Ring-matcher ablation harness — real test-set data only, no synthetic frames.

WHY THIS IS A SEPARATE SCRIPT FROM pipeline.py
==============================================
An ablation has to change exactly one thing at a time. If each configuration
re-ran YOLO and VMamba, every run would see slightly different detections
(non-deterministic GPU kernels, different cuDNN algorithm selection), and any
difference in the results would be confounded with that. It would also cost
~145 ms/frame x N frames x M configurations of GPU time for information that
does not change between configurations.

So this runs in two passes:

  PASS 1  "capture"   Runs the real pipeline front end exactly as pipeline.py
                      does — load, preprocess, YOLO detect + crop, VMamba
                      heatmaps, HeatmapProcessor — and freezes the per-frame
                      RingDetections, the per-frame crop intrinsics, and the
                      ground-truth keypoint projections into one .npz.
                      GPU is touched only here, once.

  PASS 2  "ablate"    Replays that frozen cache through N matcher
                      configurations + the real StereoPnPPoseEstimator.
                      Every configuration sees BIT-IDENTICAL inputs, so every
                      difference in the output tables is caused by the
                      matcher change and nothing else. Runs on CPU in
                      seconds, so it is cheap to iterate on.

Usage
-----
    python ring_ablation.py capture --data-dir ./renders/test \
                                    --meta-dir ./renders/meta_data \
                                    --face-normal-z 1
    python ring_ablation.py ablate  --cache ./renders/test/output/ablation_cache.npz
    python ring_ablation.py all     --data-dir ./renders/test --face-normal-z 1

    python ring_ablation.py selftest      # verifies the harness with no data

Outputs (into <data-dir>/output/ablation/ by default)
----------------------------------------------------
    ablation_results.csv      one row per configuration, every metric
    ablation_tables.md        paper-ready markdown tables
    ablation_tables.tex       the same tables as LaTeX booktabs
    ablation_report.txt       full per-configuration dump incl. firing rates
    ablation_raw.json         everything, for replotting

Ground truth
------------
The GT 2D projections are computed with the SAME code path pipeline.py uses in
`_gt_keypoint_error`: object points are rotated by `object_rotation_matrix`,
pushed through `left_w2c_base` / `right_w2c_base` and the full-frame
intrinsics, then shifted into crop pixels by the same cx_off/cy_off. They come
out in MODEL INDEX order, so the correct correspondence is the identity — this
is what `gt_correspondence` documents.

Labelling correctness is decided by NEAREST GT PROJECTION, not a pixel
tolerance: a detection labelled `m` is correct iff the GT ring point nearest
to it is `m`. That is scale-free (no threshold to retune as the object moves
towards or away from the camera) and it is the right question anyway, because
the only labelling errors that matter are ones that swap two holes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager

import numpy as np

import stereo_keypoint_filter as SKF
from stereo_keypoint_filter import StereoRingMatcher, Reason

CACHE_VERSION = 2


# =========================================================================== #
# Cached detections — duck-types heatmap_processing.RingDetections
# =========================================================================== #

class CachedDetections:
    """
    The subset of RingDetections the matcher actually reads, as numpy.

    Everything is frozen at capture time, so replaying it is deterministic:
    two configurations that differ only in a matcher flag are guaranteed to
    have been handed the same pixels.
    """
    __slots__ = ("coords", "conf", "sigma", "valid", "center",
                 "cand_coords", "cand_conf", "_center_w")

    def __init__(self, coords, conf, sigma, valid, center,
                 cand_coords, cand_conf, center_w):
        self.coords = coords
        self.conf = conf
        self.sigma = sigma
        self.valid = valid
        self.center = center
        self.cand_coords = cand_coords
        self.cand_conf = cand_conf
        self._center_w = center_w

    def center_weights(self):
        return self._center_w


def _np(x):
    """torch tensor / array -> float64 numpy, on the CPU."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


# =========================================================================== #
# Ground-truth projection (lifted verbatim from pipeline._gt_keypoint_error)
# =========================================================================== #

def project_gt(view_model, model_np, K_left, K_right,
               cx_off_L, cy_off_L, cx_off_R, cy_off_R):
    """
    (gt_uv_left, gt_uv_right, R_gt_cam_left, t_gt_cam_left) or None.

    gt_uv_* are (11, 2) in CROP pixels, in model index order.
    R_gt/t_gt are the object's rest-frame -> LEFT-camera pose, which is what
    StereoPnPPoseEstimator.estimate_pose returns, so they are directly
    comparable without any further frame juggling.
    """
    try:
        R_obj = np.array(view_model["object_rotation_matrix"], np.float64)
        wl = np.array(view_model["left_w2c_base"], np.float64)
        wr = np.array(view_model["right_w2c_base"], np.float64)
    except (KeyError, TypeError):
        return None

    X = np.c_[model_np @ R_obj.T, np.ones(len(model_np))]

    def proj(w2c, K, ox, oy):
        c = X @ w2c.T
        c = c[:, :3] / c[:, 3:]
        c = c @ K.T
        uv = c[:, :2] / c[:, 2:]
        return uv - np.array([ox, oy])            # full-image -> crop pixels

    gt_L = proj(wl, K_left, cx_off_L, cy_off_L)
    gt_R = proj(wr, K_right, cx_off_R, cy_off_R)
    R_gt = wl[:3, :3] @ R_obj
    t_gt = wl[:3, 3]
    return gt_L, gt_R, R_gt, t_gt


# =========================================================================== #
# PASS 1 — capture
# =========================================================================== #

def capture(args):
    """Run the real front end once and freeze everything the matcher needs."""
    import glob
    import torch
    from PIL import Image
    from torchvision.transforms.functional import pil_to_tensor
    from torch.nn.functional import pad

    from interface_detector import InterfaceDetector
    from Keypoint_detector import KeypointPredictor
    from heatmap_processing import HeatmapProcessor

    for sub in ("left", "right"):
        if not os.path.isdir(os.path.join(args.data_dir, sub)):
            raise FileNotFoundError(f"{args.data_dir} has no '{sub}' folder")

    obj_model = json.load(open(os.path.join(args.meta_dir, "object_keypoints.json")))
    ids = [str(k) for k in range(1, 12)]
    model_np = np.array([[obj_model[i]["x"], obj_model[i]["y"], obj_model[i]["z"]]
                         for i in ids], np.float64)
    model_np[:, 2] = model_np[:-1, 2].mean()          # force coplanar, as pipeline does
    center_3d = model_np[10].copy()
    ring_xy = model_np[:10, :2] - center_3d[:2]

    K_full = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]])

    left_images = sorted(glob.glob(f"{args.data_dir}/left/*_rgb.jpeg"))
    right_images = sorted(glob.glob(f"{args.data_dir}/right/*_rgb.jpeg"))
    json_files = sorted(glob.glob(f"{args.meta_dir}/*_params.json"))
    N = min(len(left_images), len(right_images))
    if args.max_frames:
        N = min(N, args.max_frames)
    if N == 0:
        raise RuntimeError("no stereo pairs found")
    if len(json_files) < N:
        raise RuntimeError(f"need ground truth for the ablation: found "
                           f"{len(json_files)} *_params.json for {N} frames")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector = InterfaceDetector(weights_path=args.yolo_weights, device=device,
                                 mask_mode=False, crop_size=args.crop_size)
    predictor = KeypointPredictor(weights=args.vmamba_weights, num_keypoints=11,
                                  device=device, input_size=args.crop_size)
    processor = HeatmapProcessor()
    detector(torch.empty([3, 1280, 1024]))            # warm up, as pipeline does

    half_hw = args.crop_size // 2
    rows, n_nodetect, n_nogt = [], 0, 0
    reproj_check = []

    for i in range(N):
        left_img = pil_to_tensor(Image.open(left_images[i]).convert("RGB")).float() / 255.0
        right_img = pil_to_tensor(Image.open(right_images[i]).convert("RGB")).float() / 255.0
        view_model = json.load(open(json_files[i]))

        inp = torch.stack([left_img, right_img], dim=0).to(device)
        s = inp.shape
        if (s[2] / 32) % 1 or (s[3] / 32) % 1:
            inp = pad(inp, (0, int(((s[3] // 32) + 1 - (s[3] / 32)) * 32) % 32,
                            0, int(((s[2] // 32) + 1 - (s[2] / 32)) * 32) % 32), "circular")

        cropped_img, centers = detector(inp)
        if centers is None or centers[0] is None or centers[1] is None:
            n_nodetect += 1
            continue

        cx_off_L = float(centers[0][1]) - half_hw
        cy_off_L = float(centers[0][0]) - half_hw
        cx_off_R = float(centers[1][1]) - half_hw
        cy_off_R = float(centers[1][0]) - half_hw
        K_L = np.array([[800, 0, 640.0 - cx_off_L], [0, 800, 360.0 - cy_off_L], [0, 0, 1]], np.float64)
        K_R = np.array([[800, 0, 640.0 - cx_off_R], [0, 800, 360.0 - cy_off_R], [0, 0, 1]], np.float64)

        det = processor(predictor(cropped_img))

        gt = project_gt(view_model, model_np, K_full, K_full,
                        cx_off_L, cy_off_L, cx_off_R, cy_off_R)
        if gt is None:
            n_nogt += 1
            continue
        gt_L, gt_R, R_gt, t_gt = gt

        # sanity: the stored pose must reproduce the stored projections
        P = (R_gt @ model_np.T).T + t_gt
        uv = (K_L @ P.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        reproj_check.append(float(np.abs(uv - gt_L).max()))

        cand_c = det.cand_coords
        cand_k = det.cand_conf
        rows.append(dict(
            frame=i,
            coords=_np(det.coords), conf=_np(det.conf), sigma=_np(det.sigma),
            valid=_np(det.valid), center=_np(det.center),
            cand_coords=(np.zeros((2, _np(det.coords).shape[1], 1, 2)) if cand_c is None
                         else _np(cand_c)),
            cand_conf=(np.zeros((2, _np(det.coords).shape[1], 1)) if cand_k is None
                       else _np(cand_k)),
            center_w=_np(det.center_weights()),
            gt_uv_left=gt_L, gt_uv_right=gt_R, R_gt=R_gt, t_gt=t_gt,
            K_left=K_L, K_right=K_R,
            crop_off=np.array([cx_off_L, cy_off_L, cx_off_R, cy_off_R]),
        ))
        if (i + 1) % 50 == 0:
            print(f"  captured {i + 1}/{N}", flush=True)

    if not rows:
        raise RuntimeError("captured nothing — every frame failed detection or GT")

    if reproj_check:
        worst = max(reproj_check)
        msg = f"[capture] GT self-check: max |reproject(R_gt,t_gt) - gt_uv| = {worst:.3f} px"
        print(msg + ("" if worst < 1.0 else
                     "   *** > 1 px: left_w2c_base may not be a plain rigid w2c;"
                     " pose errors below will be offset by this ***"))

    out = {k: np.stack([r[k] for r in rows]) for k in rows[0] if k != "frame"}
    out["frame"] = np.array([r["frame"] for r in rows], np.int64)
    out["model_np"] = model_np
    out["ring_xy"] = ring_xy
    out["center_3d"] = center_3d
    out["version"] = np.array([CACHE_VERSION])
    out["n_source_frames"] = np.array([N])
    out["n_no_detection"] = np.array([n_nodetect])

    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    np.savez_compressed(args.cache, **out)
    print(f"[capture] {len(rows)}/{N} frames cached "
          f"({n_nodetect} no detection, {n_nogt} no GT) -> {args.cache}")
    return args.cache


def load_cache(path):
    z = np.load(path, allow_pickle=False)
    if int(z["version"][0]) != CACHE_VERSION:
        raise RuntimeError(f"cache version {int(z['version'][0])} != {CACHE_VERSION}; re-run capture")
    return {k: z[k] for k in z.files}


# =========================================================================== #
# Ablation patches — mechanisms with no constructor flag of their own
# =========================================================================== #

@contextmanager
def patched_whitening(mode: str):
    """
    Ablate STEP 1, the ellipse fit.

      "full"        untouched: direct conic + RANSAC (the method)
      "no_ransac"   direct conic on ALL points, no consensus set. Isolates the
                    robustness of the fit from the fact of fitting an ellipse.
      "circle"      no fit at all: a circle about the network's face-centre
                    channel, radius = mean detection radius. This is the
                    "why bother de-squashing" baseline — under an oblique view
                    the raw angles are no longer monotone in the true ring
                    angle, so the cyclic DP is fed a distorted ordering.
    """
    if mode == "full":
        yield
        return
    original = SKF.robust_whitening

    def circle(pts, center, *a, **kw):
        pts = np.asarray(pts, np.float64)
        c = np.asarray(center, np.float64)
        r = float(np.mean(np.linalg.norm(pts - c, axis=1)))
        return c.copy(), np.eye(2) / max(r, 1e-6), np.ones(len(pts), bool)

    def no_ransac(pts, center, *a, **kw):
        pts = np.asarray(pts, np.float64)
        c = np.asarray(center, np.float64)
        if len(pts) < 5:
            return circle(pts, center)
        p = SKF._fit_conic(pts)
        ctr, shape = SKF._conic_to_center_shape(p)
        if ctr is None:
            return circle(pts, center)
        w, V = shape
        T = (V * np.sqrt(w)[None, :]) @ V.T
        return ctr, T, np.ones(len(pts), bool)

    SKF.robust_whitening = {"circle": circle, "no_ransac": no_ransac}[mode]
    try:
        yield
    finally:
        SKF.robust_whitening = original


@contextmanager
def patched_monocular(enabled: bool):
    """
    Ablate STEP 3, the joint left+right angular cost.

    The matcher scores every labelling hypothesis with 0.5*(left residual +
    right residual), so one labelling is evaluated in both images and the two
    views cannot disagree. Feeding the right view's angles as a copy of the
    left's collapses that to a monocular cost while leaving everything else —
    including the two-view homography re-scoring — identical.
    """
    if not enabled:
        yield
        return
    original = SKF.cyclic_match

    def mono(model_ang, aL, aR, *a, **kw):
        return original(model_ang, aL, aL, *a, **kw)

    SKF.cyclic_match = mono
    try:
        yield
    finally:
        SKF.cyclic_match = original


class _NoHandedness(StereoRingMatcher):
    """
    Ablate the handedness (chirality) rejection while keeping the mirror
    search disabled, so ONLY the rejection is removed.

    Locking `_orientation_locked` immediately keeps `allow_mirror=False` (the
    production behaviour after frame 1) while leaving `expected_orientation`
    at None, which is what the rejection test keys off.
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._orientation_locked = True
        self.expected_orientation = None

    def commit(self, res):
        super().commit(res)
        self._orientation_locked = True
        self.expected_orientation = None


class _AlwaysMirror(StereoRingMatcher):
    """Never lock handedness: pays the 2x hypothesis cost on every frame."""

    def commit(self, res):
        super().commit(res)
        self._orientation_locked = False
        self.expected_orientation = None


# =========================================================================== #
# The ablation grid
# =========================================================================== #
# Each entry: (group, name, description, matcher class, ctor kwargs,
#              use_pose_scorer, whitening patch, monocular patch)

def ablation_grid(include_slow=True):
    G = []

    def add(group, name, desc, kw=None, cls=StereoRingMatcher, scorer=True,
            whiten="full", mono=False):
        G.append(dict(group=group, name=name, desc=desc, cls=cls,
                      kwargs=dict(kw or {}), scorer=scorer,
                      whiten=whiten, mono=mono))

    add("reference", "full",
        "all mechanisms enabled (the proposed method)")

    # --- step 1: ellipse fit + whitening ---------------------------------- #
    add("step1_whitening", "whiten:no-RANSAC",
        "direct conic on all points, no consensus set", whiten="no_ransac")
    add("step1_whitening", "whiten:circle",
        "no ellipse fit; circle about the face-centre channel", whiten="circle")

    # --- step 3: joint stereo angular cost -------------------------------- #
    add("step3_stereo_cost", "cost:monocular",
        "DP cost from the left view only", mono=True)

    # --- step 4: homography re-scoring of DP survivors -------------------- #
    add("step4_homography", "rescore:top1",
        "take the best DP hypothesis, no homography re-scoring",
        kw=dict(topk=1))
    add("step4_homography", "rescore:top3",
        "re-score only the 3 best DP hypotheses", kw=dict(topk=3))
    if include_slow:
        add("step4_homography", "rescore:top10",
            "re-score the 10 best DP hypotheses", kw=dict(topk=10))

    # --- step 5: temporal continuity -------------------------------------- #
    add("step5_temporal", "temporal:off",
        "no continuity term; every frame decided independently",
        kw=dict(temporal_weight=0.0))
    add("step5_temporal", "temporal:x2",
        "double the continuity weight", kw=dict(temporal_weight=1.2))

    # --- step 6: runner-up heat-map peak swap ----------------------------- #
    add("step6_polish", "polish:off",
        "never substitute a runner-up peak", kw=dict(polish_candidates=False))
    add("step6_polish", "polish:1round",
        "at most one swap per view per frame", kw=dict(polish_rounds=1))
    add("step6_polish", "polish:5rounds",
        "up to five swaps per view per frame", kw=dict(polish_rounds=5))

    # --- step 7: adjacent-pair thinning ----------------------------------- #
    add("step7_prune", "prune:downweight",
        "each member of a k-cluster gets weight 1/k", kw=dict(prune_adjacent="downweight"))
    add("step7_prune", "prune:drop",
        "keep the highest-confidence member of each cluster", kw=dict(prune_adjacent="drop"))
    add("step7_prune", "prune:static",
        "keep the lowest model index of each cluster", kw=dict(prune_adjacent="static"))

    # --- guards ----------------------------------------------------------- #
    add("guards", "arbitration:off",
        "no PnP tie-break; the homography score decides alone", scorer=False)
    add("guards", "arbitration:top2",
        "arbitrate at most 2 candidates", kw=dict(arbitrate_topk=2))
    add("guards", "arbitration:wide",
        "arbitrate whenever the top two are within 2.0", kw=dict(tie_margin=2.0))
    add("guards", "handedness:off",
        "accept labellings of either chirality", cls=_NoHandedness)
    add("guards", "handedness:never-lock",
        "search both traversal directions on every frame", cls=_AlwaysMirror)
    add("guards", "axis-gate:off",
        "no edge-on rejection", kw=dict(min_axis_ratio=0.0))
    add("guards", "axis-gate:0.35",
        "reject views more foreshortened than 0.35", kw=dict(min_axis_ratio=0.35))
    add("guards", "rms-gate:off",
        "emit every labelling regardless of homography residual",
        kw=dict(max_rms_px=float("inf")))
    add("guards", "rms-gate:3px",
        "tighten the homography residual gate to 3 px", kw=dict(max_rms_px=3.0))

    # --- cost knobs -------------------------------------------------------- #
    add("cost", "ransac:8",
        "8 RANSAC iterations instead of 32", kw=dict(ransac_iters=8))
    add("cost", "gate:20deg",
        "tighter angular gate on detection->slot pairs", kw=dict(gate_deg=20.0))
    add("cost", "gate:45deg",
        "looser angular gate", kw=dict(gate_deg=45.0))
    return G


# =========================================================================== #
# Replay + metrics
# =========================================================================== #

def _geodesic_deg(Ra, Rb):
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def obliquity(cache):
    """
    Per-frame |cos| between the outward face normal and the direction from the
    face to the camera. 1 = head on, 0 = edge on. Derived from GROUND TRUTH, so
    it is identical for every configuration and can be used as a fair
    difficulty stratifier.
    """
    R = cache["R_gt"]
    t = cache["t_gt"]
    n_cam = R[:, :, 2]                                     # R_gt @ [0,0,1]
    d = -t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)
    return np.abs(np.sum(n_cam * d, axis=1))


def replay(cache, cfg, args, estimator_factory, pair_members, hard_mask=None):
    """
    Run one configuration over the whole cached sequence.

    Returns a metrics dict. The matcher is timed with a wall clock around the
    call, which INCLUDES the pose scorer, because that is what the pipeline
    pays; the per-stage breakdown from `matcher.prof` separates it out.
    """
    model_np = cache["model_np"]
    ring_xy = cache["ring_xy"]
    center_3d = cache["center_3d"]
    n = len(cache["frame"])

    matcher = cfg["cls"](ring_xy, profile=True, **cfg["kwargs"])
    estimator = estimator_factory()

    tracker = quality_fn = None
    if not args.no_temporal:
        from temporal import PoseTracker, quality_from_result
        quality_fn = quality_from_result
        tracker = PoseTracker(max_rot_step_deg=args.max_rot_step_deg,
                              max_trans_step=args.max_trans_step)

    if hard_mask is None:
        hard_mask = np.zeros(n, bool)
    lat = []
    hard_det_tot = hard_det_cor = 0
    hard_rot = []
    hard_matched = hard_total = 0
    n_ok = n_posed = 0
    det_tot = det_cor = 0
    frames_exact = 0
    pair_tot = pair_cor = iso_tot = iso_cor = 0
    kp_err = []
    rot_err, trans_err = [], []
    n_points = []
    overrides = overrides_correct = 0

    for idx in range(n):
        det = CachedDetections(
            cache["coords"][idx], cache["conf"][idx], cache["sigma"][idx],
            cache["valid"][idx], cache["center"][idx],
            cache["cand_coords"][idx], cache["cand_conf"][idx],
            cache["center_w"][idx])

        estimator.K_left = cache["K_left"][idx]
        estimator.K_right = cache["K_right"][idx]
        predicted = None if tracker is None else tracker.predict()

        def _scorer(uL, uR, mi):
            return estimator.score_correspondence(uL, uR, model_np[mi],
                                                  predicted_pose=predicted)

        t0 = time.perf_counter()
        match = matcher(det, pose_scorer=(_scorer if cfg["scorer"] else None))
        lat.append((time.perf_counter() - t0) * 1e3)

        is_hard = bool(hard_mask[idx])
        hard_total += int(is_hard)
        if not match.ok:
            matcher.commit(match)
            if tracker is not None:
                tracker.miss()
            continue
        n_ok += 1
        hard_matched += int(is_hard)
        n_points.append(match.n)

        # ---- labelling accuracy vs GT (nearest GT ring projection) ------- #
        gl = cache["gt_uv_left"][idx][:10]
        gr = cache["gt_uv_right"][idx][:10]
        nl = np.argmin(np.linalg.norm(match.uv_left[:, None] - gl[None], axis=2), axis=1)
        nr = np.argmin(np.linalg.norm(match.uv_right[:, None] - gr[None], axis=2), axis=1)
        correct = (nl == match.model_idx) & (nr == match.model_idx)
        det_tot += match.n
        det_cor += int(correct.sum())
        frames_exact += int(correct.all())

        if is_hard:
            hard_det_tot += match.n
            hard_det_cor += int(correct.sum())

        in_pair = np.isin(match.model_idx, pair_members)
        pair_tot += int(in_pair.sum());  pair_cor += int((correct & in_pair).sum())
        iso_tot += int((~in_pair).sum()); iso_cor += int((correct & ~in_pair).sum())

        kp_err.append(float(np.linalg.norm(match.uv_left - gl[match.model_idx], axis=1).mean()))

        agree = match.model_idx == match.channel_idx
        overrides += int((~agree).sum())
        overrides_correct += int((~agree & correct).sum())

        # ---- pose ------------------------------------------------------- #
        object_pts = np.vstack([model_np[match.model_idx], center_3d])
        uv_left = np.vstack([match.uv_left, det.center[0]])
        uv_right = np.vstack([match.uv_right, det.center[1]])
        w_left = np.concatenate([match.w_left, [det.center_weights()[0]]])
        w_right = np.concatenate([match.w_right, [det.center_weights()[1]]])

        result = estimator.estimate_pose(object_pts, uv_left, uv_right,
                                         w_left, w_right, predicted_pose=predicted)
        bad = (not result.success
               or max(result.reprojection_error_left,
                      result.reprojection_error_right) > args.max_reproj_px)
        if bad:
            matcher.commit(type(match)(ok=False))
            if tracker is not None:
                tracker.miss()
            continue

        R_est = np.asarray(result.rotation_matrix, np.float64)
        t_est = np.asarray(result.translation_vector, np.float64).reshape(3)

        accepted = True
        if tracker is not None:
            out = tracker.update(R_est, t_est.reshape(3, 1), quality_fn(result))
            accepted = out.accepted
            if accepted and not args.no_smoothing:
                R_est = np.asarray(out.R, np.float64)
                t_est = np.asarray(out.t, np.float64).reshape(3)
        matcher.commit(match if accepted else type(match)(ok=False))
        if not accepted:
            continue

        n_posed += 1
        if is_hard:
            hard_rot.append(_geodesic_deg(cache["R_gt"][idx], R_est))
        rot_err.append(_geodesic_deg(cache["R_gt"][idx], R_est))
        trans_err.append(float(np.linalg.norm(t_est - cache["t_gt"][idx])))

    p = matcher.prof
    lat = np.asarray(lat)
    rot_err = np.asarray(rot_err)
    trans_err = np.asarray(trans_err)

    def q(a, f, default=float("nan")):
        return float(f(a)) if len(a) else default

    return dict(
        group=cfg["group"], name=cfg["name"], desc=cfg["desc"],
        frames=n,
        matched=n_ok, match_rate=n_ok / max(n, 1),
        posed=n_posed, pose_rate=n_posed / max(n, 1),
        ms_mean=q(lat, np.mean), ms_median=q(lat, np.median),
        ms_p95=q(lat, lambda a: np.percentile(a, 95)),
        det_acc=det_cor / max(det_tot, 1), det_total=det_tot,
        frame_exact=frames_exact / max(n_ok, 1),
        acc_paired=pair_cor / max(pair_tot, 1), n_paired=pair_tot,
        acc_isolated=iso_cor / max(iso_tot, 1), n_isolated=iso_tot,
        kp_err_px=q(np.asarray(kp_err), np.mean),
        rot_median=q(rot_err, np.median), rot_mean=q(rot_err, np.mean),
        rot_p95=q(rot_err, lambda a: np.percentile(a, 95)),
        rot_under_2deg=float(np.mean(rot_err < 2.0)) if len(rot_err) else float("nan"),
        trans_median_mm=q(trans_err, np.median) * 1000.0,
        points_mean=q(np.asarray(n_points, float), np.mean),
        hard_frames=hard_total,
        hard_match_rate=hard_matched / max(hard_total, 1),
        hard_det_acc=hard_det_cor / max(hard_det_tot, 1),
        hard_rot_median=q(np.asarray(hard_rot), np.median),
        hard_rot_p95=q(np.asarray(hard_rot), lambda a: np.percentile(a, 95)),
        overrides=overrides,
        override_precision=overrides_correct / max(overrides, 1),
        # firing rates / stage timings straight off the profiler
        fire_polish=p.polish_fired_frames / max(p.polish_frames, 1),
        polish_channels=p.polish_channels,
        polish_gain=float(np.mean(p.polish_gains)) if p.polish_gains else 0.0,
        fire_arbitration=p.arb_frames / max(p.frames, 1),
        arb_changed=p.arb_changed / max(p.arb_frames, 1),
        arb_solves=p.arb_candidates,
        fire_axis_gate=p.axis_gate_fired / max(p.frames, 1),
        axis_ratio_min=float(np.min(p.axis_ratios)) if p.axis_ratios else float("nan"),
        axis_ratio_p1=float(np.percentile(p.axis_ratios, 1)) if p.axis_ratios else float("nan"),
        handedness_rejected=p.handedness_rejected,
        hypotheses_per_frame=p.hyp_enumerated / max(p.frames, 1),
        stage_ms={k: (p.t[k] / p.c[k] * 1e3 if p.c[k] else 0.0) for k in p.STAGES},
        rejections=dict(p.reasons),
    )


# =========================================================================== #
# Reporting
# =========================================================================== #

CSV_COLS = ["group", "name", "desc", "frames", "matched", "match_rate", "posed",
            "pose_rate", "ms_mean", "ms_median", "ms_p95", "det_acc", "det_total",
            "frame_exact", "acc_paired", "n_paired", "acc_isolated", "n_isolated",
            "kp_err_px", "rot_median", "rot_mean", "rot_p95", "rot_under_2deg",
            "trans_median_mm", "points_mean", "overrides", "override_precision",
            "fire_polish", "polish_channels", "polish_gain", "fire_arbitration",
            "arb_changed", "arb_solves", "fire_axis_gate", "axis_ratio_min",
            "axis_ratio_p1", "handedness_rejected", "hypotheses_per_frame", "ms_std",
           "hard_frames", "hard_match_rate", "hard_det_acc", "hard_rot_median",
           "hard_rot_p95"]

MAIN_TABLE = [
    ("Configuration", "name", "{}"),
    ("ms/frame", "ms_mean", "{:.2f}"),
    ("Solved", "match_rate", "{:.1%}"),
    ("Label acc.", "det_acc", "{:.2%}"),
    ("Frame exact", "frame_exact", "{:.1%}"),
    ("Rot. median", "rot_median", "{:.3f}"),
    ("Rot. p95", "rot_p95", "{:.3f}"),
    ("Trans. med (mm)", "trans_median_mm", "{:.2f}"),
]


def _fmt(row, key, spec):
    v = row[key]
    if isinstance(v, float) and not np.isfinite(v):
        return "--"
    return spec.format(v)


def markdown_tables(results):
    ref = next(r for r in results if r["name"] == "full")
    L = ["# Ring matcher ablation — real test set", "",
         f"{ref['frames']} frames from the test set, identical cached detections "
         f"for every row.", ""]

    L.append("## Main ablation")
    L.append("")
    L.append("| " + " | ".join(h for h, _, _ in MAIN_TABLE) + " | vs full |")
    L.append("|" + "---|" * (len(MAIN_TABLE) + 1))
    for r in results:
        cells = [_fmt(r, k, s) for _, k, s in MAIN_TABLE]
        d = r["det_acc"] - ref["det_acc"]
        delta = "reference" if r["name"] == "full" else f"{100 * d:+.2f} pp"
        L.append("| " + " | ".join(cells) + f" | {delta} |")
    L.append("")

    L.append("## Adjacent-pair breakdown")
    L.append("")
    L.append("Labelling accuracy split by whether the hole belongs to one of the "
             "close pairs. If the pairs are where the errors live, thinning them "
             "is justified; if not, thinning only costs points.")
    L.append("")
    L.append("| Configuration | Paired holes | n | Isolated holes | n | Points/frame |")
    L.append("|---|---|---|---|---|---|")
    for r in results:
        L.append(f"| {r['name']} | {r['acc_paired']:.2%} | {r['n_paired']} | "
                 f"{r['acc_isolated']:.2%} | {r['n_isolated']} | {r['points_mean']:.2f} |")
    L.append("")

    L.append("## Hard subset — the most oblique frames")
    L.append("")
    L.append(f"The {ref['hard_frames']} most oblique frames, chosen by ground-truth "
             "view angle so the subset is identical for every row. Guards and "
             "tie-breakers earn their keep here, not in the mean.")
    L.append("")
    L.append("| Configuration | Solved (hard) | Label acc. (hard) | Rot. median (hard) | Rot. p95 (hard) |")
    L.append("|---|---|---|---|---|")
    for r in results:
        L.append(f"| {r['name']} | {r['hard_match_rate']:.1%} | {r['hard_det_acc']:.2%} | "
                 f"{r['hard_rot_median']:.3f} | {r['hard_rot_p95']:.3f} |")
    L.append("")

    L.append("## Firing rates and stage cost (reference configuration)")
    L.append("")
    L.append("| Mechanism | Fires on | Effect when it fires | Stage cost |")
    L.append("|---|---|---|---|")
    s = ref["stage_ms"]
    L.append(f"| Ellipse fit + whitening | every frame | — | {s['whiten']:.2f} ms |")
    L.append(f"| Cyclic DP enumeration | every frame | "
             f"{ref['hypotheses_per_frame']:.0f} hypotheses | {s['enumerate']:.2f} ms |")
    L.append(f"| Homography re-scoring | every frame | — | {s['score']:.2f} ms |")
    L.append(f"| Runner-up peak swap | {ref['fire_polish']:.1%} of frames | "
             f"{ref['polish_gain']:.2f} px mean rms gain | {s['polish']:.2f} ms |")
    L.append(f"| PnP arbitration | {ref['fire_arbitration']:.1%} of frames | "
             f"changes the winner {ref['arb_changed']:.1%} of runs | {s['arbitrate']:.2f} ms |")
    L.append(f"| Handedness rejection | {ref['handedness_rejected']} candidates total | "
             f"— | (inside score) |")
    L.append(f"| Axis-ratio gate | {ref['fire_axis_gate']:.2%} of frames | "
             f"observed min ratio {ref['axis_ratio_min']:.3f} | negligible |")
    L.append("")

    L.append("## Rejection breakdown (reference configuration)")
    L.append("")
    L.append("| Reason | Frames | Share |")
    L.append("|---|---|---|")
    for code, k in sorted(ref["rejections"].items(), key=lambda kv: -kv[1]):
        if code == Reason.OK:
            continue
        L.append(f"| `{code}` | {k} | {100 * k / max(ref['frames'], 1):.1f}% |")
    if len(ref["rejections"]) <= 1:
        L.append("| (none) | 0 | 0.0% |")
    return "\n".join(L) + "\n"


def latex_table(results):
    ref = next(r for r in results if r["name"] == "full")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{Ring-matcher ablation on the test set. All rows replay "
         r"identical cached detections, so every difference is attributable to "
         r"the matcher configuration alone.}",
         r"\label{tab:ring-ablation}",
         r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r"Configuration & ms/frame & Solved & Label acc. & Frame exact & "
         r"Rot. med. ($^\circ$) & Trans. med. (mm) \\", r"\midrule"]
    last = None
    for r in results:
        if last is not None and r["group"] != last:
            L.append(r"\midrule")
        last = r["group"]
        name = r["name"].replace("_", r"\_")
        L.append(f"{name} & {r['ms_mean']:.2f} & {100*r['match_rate']:.1f}\\% & "
                 f"{100*r['det_acc']:.2f}\\% & {100*r['frame_exact']:.1f}\\% & "
                 f"{r['rot_median']:.3f} & {r['trans_median_mm']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"


def text_report(results, cache):
    L = ["=" * 78, "RING MATCHER ABLATION — REAL TEST SET", "=" * 78,
         f"frames cached          : {len(cache['frame'])}",
         f"source frames          : {int(cache['n_source_frames'][0])}",
         f"lost to no detection   : {int(cache['n_no_detection'][0])}",
         ""]
    for r in results:
        L.append("-" * 78)
        L.append(f"[{r['group']}] {r['name']}")
        L.append(f"  {r['desc']}")
        L.append(f"  latency        {r['ms_mean']:.2f} ms mean / {r['ms_median']:.2f} median "
                 f"/ {r['ms_p95']:.2f} p95")
        L.append(f"  solved         {r['matched']}/{r['frames']} ({r['match_rate']:.1%})   "
                 f"pose accepted {r['posed']} ({r['pose_rate']:.1%})")
        L.append(f"  labelling      per-detection {r['det_acc']:.2%} ({r['det_total']} dets)   "
                 f"per-frame exact {r['frame_exact']:.1%}")
        L.append(f"                 paired holes {r['acc_paired']:.2%}   "
                 f"isolated holes {r['acc_isolated']:.2%}")
        L.append(f"  keypoint error {r['kp_err_px']:.2f} px mean (left view, assigned points)")
        L.append(f"  pose           rot median {r['rot_median']:.3f} deg  mean {r['rot_mean']:.3f}  "
                 f"p95 {r['rot_p95']:.3f}  <2deg {r['rot_under_2deg']:.1%}")
        L.append(f"                 trans median {r['trans_median_mm']:.2f} mm")
        L.append(f"  points/frame   {r['points_mean']:.2f}")
        L.append(f"  HARD subset    solved {r['hard_match_rate']:.1%}  "
                 f"label {r['hard_det_acc']:.2%}  rot median {r['hard_rot_median']:.3f} deg  "
                 f"p95 {r['hard_rot_p95']:.3f} deg  ({r['hard_frames']} frames)")
        L.append(f"  overrides      {r['overrides']} ({r['override_precision']:.1%} of them correct)")
        s = r["stage_ms"]
        L.append("  stages (ms)    " + "  ".join(f"{k}={s[k]:.2f}" for k in
                                                 ("whiten", "enumerate", "score",
                                                  "arbitrate", "polish", "prune", "total")))
        rej = {k: v for k, v in r["rejections"].items() if k != Reason.OK}
        L.append(f"  rejections     {rej if rej else '(none)'}")
    return "\n".join(L) + "\n"


# =========================================================================== #
# Fallback PnP (selftest only)
# =========================================================================== #

class _FallbackPnP:
    """
    Minimal planar-PnP stand-in so `selftest` can exercise the harness without
    the project's pose_predictor. NEVER used for real runs — the real
    StereoPnPPoseEstimator is imported when it is available, and the report
    records which one ran.
    """
    from dataclasses import dataclass as _dc

    def __init__(self, K, baseline):
        self.K_left = K.copy()
        self.K_right = K.copy()
        self.baseline = np.asarray(baseline, np.float64).reshape(3)

    def _reproj(self, R, t, X, uvL, uvR):
        P = (R @ X.T).T + t
        pl = (self.K_left @ P.T).T; pl = pl[:, :2] / pl[:, 2:3]
        pr = (self.K_right @ (P + self.baseline).T).T; pr = pr[:, :2] / pr[:, 2:3]
        return (float(np.sqrt(np.mean(np.sum((pl - uvL) ** 2, 1)))),
                float(np.sqrt(np.mean(np.sum((pr - uvR) ** 2, 1)))))

    def _solve(self, X, uvL, uvR):
        import cv2
        try:
            n, rvs, tvs, _ = cv2.solvePnPGeneric(
                X, uvL.reshape(-1, 1, 2), self.K_left, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return None
        if not n:
            return None
        best = None
        for rv, tv in zip(rvs, tvs):
            R, _ = cv2.Rodrigues(rv)
            eL, eR = self._reproj(R, tv.ravel(), X, uvL, uvR)
            if best is None or eL + eR < best[0]:
                best = (eL + eR, R, tv.ravel(), eL, eR)
        return best

    def estimate_pose(self, X, uvL, uvR, wL, wR, predicted_pose=None):
        import types
        b = self._solve(np.asarray(X, np.float64), np.asarray(uvL, np.float64),
                        np.asarray(uvR, np.float64))
        if b is None:
            return types.SimpleNamespace(success=False, rotation_matrix=np.eye(3),
                                         translation_vector=np.zeros(3),
                                         reprojection_error_left=float("inf"),
                                         reprojection_error_right=float("inf"),
                                         num_inliers=0, reason="failed")
        _, R, t, eL, eR = b
        return types.SimpleNamespace(success=True, rotation_matrix=R,
                                     translation_vector=t,
                                     reprojection_error_left=eL,
                                     reprojection_error_right=eR,
                                     num_inliers=len(X), reason="")

    def score_correspondence(self, uvL, uvR, X, predicted_pose=None):
        b = self._solve(np.asarray(X, np.float64), np.asarray(uvL, np.float64),
                        np.asarray(uvR, np.float64))
        return float("inf") if b is None else float(b[0])


# =========================================================================== #
# Driver
# =========================================================================== #

def ablate(args):
    cache = load_cache(args.cache)
    ring_xy = cache["ring_xy"]
    model_ang = np.arctan2(ring_xy[:, 1], ring_xy[:, 0])
    clusters = SKF.find_angular_clusters(model_ang, np.deg2rad(args.adjacent_sep_deg))
    pair_members = np.array(sorted(i for g in clusters if len(g) > 1 for i in g), np.int64)
    print(f"[ablate] {len(cache['frame'])} cached frames")
    print(f"[ablate] angular clusters: {clusters}")
    print(f"[ablate] holes in a close pair: {pair_members.tolist()}")

    # Difficulty stratification. Guards earn their keep in the tail, not the
    # mean, so every metric is also reported on the most oblique quartile.
    vc = obliquity(cache)
    thr = float(np.percentile(vc, 100.0 * args.hard_quantile))
    hard_mask = vc <= thr
    print(f"[ablate] obliquity |cos|: min={vc.min():.3f} p25={np.percentile(vc,25):.3f} "
          f"median={np.median(vc):.3f} max={vc.max():.3f}")
    print(f"[ablate] hard subset = {int(hard_mask.sum())} frames with |cos| <= {thr:.3f}")

    try:
        from pose_predictor import StereoPnPPoseEstimator
        face_normal = (None if abs(args.face_normal_z) < 0.5
                       else np.array([0.0, 0.0, float(np.sign(args.face_normal_z))]))

        def factory():
            return StereoPnPPoseEstimator(
                camera_matrix_left=cache["K_left"][0].copy(),
                camera_matrix_right=cache["K_right"][0].copy(),
                R_stereo=np.eye(3), t_stereo=np.array([[-1.0], [0.0], [0.0]]),
                reproj_threshold=args.max_reproj_px, min_inliers=5,
                face_normal_obj=face_normal)
        pnp_name = "StereoPnPPoseEstimator (project)"
    except ImportError:
        K = cache["K_left"][0]
        def factory():
            return _FallbackPnP(K, [-0.06, 0.0, 0.0])
        pnp_name = "_FallbackPnP (SELFTEST ONLY — not for paper numbers)"
    print(f"[ablate] PnP: {pnp_name}")

    grid = ablation_grid(include_slow=not args.fast)
    if args.only:
        keep = set(args.only.split(","))
        grid = [c for c in grid if c["name"] in keep or c["group"] in keep
                or c["name"] == "full"]

    results = []
    for cfg in grid:
        with patched_whitening(cfg["whiten"]), patched_monocular(cfg["mono"]):
            # untimed warm-up so BLAS/first-call costs do not land on row 1
            warm_m = cfg["cls"](ring_xy, profile=False, **cfg["kwargs"])
            for k in range(min(5, len(cache["frame"]))):
                warm_m(CachedDetections(
                    cache["coords"][k], cache["conf"][k], cache["sigma"][k],
                    cache["valid"][k], cache["center"][k], cache["cand_coords"][k],
                    cache["cand_conf"][k], cache["center_w"][k]))
            reps = [replay(cache, cfg, args, factory, pair_members, hard_mask)
                    for _ in range(args.repeats)]
        r = reps[0]
        r["ms_mean"] = float(np.mean([x["ms_mean"] for x in reps]))
        r["ms_std"] = float(np.std([x["ms_mean"] for x in reps]))
        r["repeats"] = args.repeats
        results.append(r)
        print(f"  {r['name']:<24s} {r['ms_mean']:7.2f} ms  solved {r['match_rate']:6.1%}  "
              f"label {r['det_acc']:7.2%}  rot med {r['rot_median']:.3f} deg")

    os.makedirs(args.out_dir, exist_ok=True)
    import csv
    with open(os.path.join(args.out_dir, "ablation_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)
    with open(os.path.join(args.out_dir, "ablation_tables.md"), "w") as f:
        f.write(markdown_tables(results))
    with open(os.path.join(args.out_dir, "ablation_tables.tex"), "w") as f:
        f.write(latex_table(results))
    with open(os.path.join(args.out_dir, "ablation_report.txt"), "w") as f:
        f.write(text_report(results, cache))
    with open(os.path.join(args.out_dir, "ablation_raw.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)

    print()
    print(text_report(results, cache))
    print(f"[ablate] wrote CSV / markdown / LaTeX / JSON to {args.out_dir}")
    return results


def selftest(args):
    """Exercise every code path with a tiny generated cache and no GPU."""
    print("[selftest] building a synthetic cache (harness check only — these "
          "numbers are NOT results)")
    rng = np.random.default_rng(0)
    n_slots, radius = 7, 0.05
    base = np.arange(n_slots) * (2 * np.pi / n_slots)
    half = np.deg2rad(16.0) / 2
    angs = []
    for s in range(n_slots):
        if s in (0, 2, 4):
            angs += [base[s] - half, base[s] + half]
        else:
            angs.append(base[s])
    angs = np.asarray(angs)
    ring_xy = np.stack([radius * np.cos(angs), radius * np.sin(angs)], 1)
    model_np = np.hstack([np.vstack([ring_xy, [[0, 0]]]), np.zeros((11, 1))])
    K = np.array([[800.0, 0, 360.0], [0, 800.0, 360.0], [0, 0, 1.0]])
    base_line = np.array([-0.06, 0.0, 0.0])

    def rot(axis, a):
        axis = axis / np.linalg.norm(axis)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * (Kx @ Kx)

    N = 60
    rows = []
    for f in range(N):
        R = rot(np.array([1., .3, 0.]), np.deg2rad(55)) @ rot(np.array([0, 0, 1.]), np.deg2rad(6) * f)
        t = np.array([0.0, 0.0, 0.55])
        P = (R @ model_np.T).T + t
        gl = (K @ P.T).T; gl = gl[:, :2] / gl[:, 2:3]
        pr = (K @ (P + base_line).T).T; gr = pr[:, :2] / pr[:, 2:3]
        coords = np.zeros((2, 10, 2)); cand = np.zeros((2, 10, 3, 2))
        conf = np.zeros((2, 10)); sigma = np.zeros((2, 10)); valid = np.zeros((2, 10), bool)
        for v, g in ((0, gl), (1, gr)):
            for k in range(10):
                if rng.random() < 0.05:
                    continue
                valid[v, k] = True
                conf[v, k] = rng.uniform(.5, .95); sigma[v, k] = rng.uniform(.6, 1.6)
                pt = g[k] + rng.normal(0, .9, 2)
                coords[v, k] = pt; cand[v, k, 0] = pt
                cand[v, k, 1] = g[k] + rng.normal(0, 3, 2)
                cand[v, k, 2] = g[k] + rng.normal(0, 6, 2)
        rows.append(dict(coords=coords, conf=conf, sigma=sigma, valid=valid,
                         center=np.stack([gl[10], gr[10]]), cand_coords=cand,
                         cand_conf=np.ones((2, 10, 3)), center_w=np.array([1.0, 1.0]),
                         gt_uv_left=gl, gt_uv_right=gr, R_gt=R, t_gt=t,
                         K_left=K, K_right=K, crop_off=np.zeros(4)))

    cache = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    cache["frame"] = np.arange(N, dtype=np.int64)
    cache["model_np"] = model_np
    cache["ring_xy"] = ring_xy
    cache["center_3d"] = model_np[10]
    cache["version"] = np.array([CACHE_VERSION])
    cache["n_source_frames"] = np.array([N])
    cache["n_no_detection"] = np.array([0])

    args.cache = os.path.join(args.out_dir, "selftest_cache.npz")
    os.makedirs(args.out_dir, exist_ok=True)
    np.savez_compressed(args.cache, **cache)
    args.no_temporal = True
    args.fast = True
    res = ablate(args)
    ref = next(r for r in res if r["name"] == "full")
    assert ref["matched"] > 0.8 * N, "harness produced an implausible match rate"
    assert np.isfinite(ref["rot_median"]), "pose metrics did not populate"
    print("\n[selftest] PASSED — the harness works end to end.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["capture", "ablate", "all", "selftest"])
    p.add_argument("--data-dir", default="./renders/test")
    p.add_argument("--meta-dir", default="./renders/meta_data")
    p.add_argument("--cache", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--yolo-weights",
                   default="./checkpoints/finetuned/yolov8s-seg-finetuned/weights/best.pt")
    p.add_argument("--vmamba-weights",
                   default="./checkpoints/finetuned/vmamba_heat_compound2/best.pt")
    p.add_argument("--crop-size", type=int, default=256)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--face-normal-z", type=float, default=0.0)
    p.add_argument("--max-reproj-px", type=float, default=8.0)
    p.add_argument("--max-rot-step-deg", type=float, default=20.0)
    p.add_argument("--max-trans-step", type=float, default=0.1)
    p.add_argument("--no-temporal", action="store_true")
    p.add_argument("--no-smoothing", action="store_true")
    p.add_argument("--adjacent-sep-deg", type=float, default=25.0)
    p.add_argument("--repeats", type=int, default=1,
                   help="re-run each configuration this many times and average "
                        "the latency (accuracy is deterministic)")
    p.add_argument("--fast", action="store_true", help="skip the slower rows")
    p.add_argument("--hard-quantile", type=float, default=0.25,
                   help="fraction of the most oblique frames forming the HARD "
                        "subset that every metric is also reported on")
    p.add_argument("--only", default=None,
                   help="comma-separated config or group names to run")
    args = p.parse_args()

    if args.out_dir is None:
        args.out_dir = os.path.join(args.data_dir, "output", "ablation")
    if args.cache is None:
        args.cache = os.path.join(args.out_dir, "ablation_cache.npz")

    if args.command == "capture":
        capture(args)
    elif args.command == "ablate":
        ablate(args)
    elif args.command == "all":
        capture(args)
        ablate(args)
    else:
        selftest(args)


if __name__ == "__main__":
    main()
