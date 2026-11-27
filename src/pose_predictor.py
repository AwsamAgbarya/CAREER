from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

_EPS = 1e-12

# Starting poses that share an inlier set and lie this close to an already
# refined start converge to the same pose; they reuse that refinement.
_DEDUP_ROT_DEG = 2.0
_DEDUP_TRANS_REL = 0.02
_LM_MAX_ITER = 50


def _geodesic_deg(Ra, Rb) -> float:
    c = (np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


@dataclass
class PoseEstimationResult:
    success: bool
    rotation_matrix: np.ndarray
    translation_vector: np.ndarray
    rvec: np.ndarray
    tvec: np.ndarray
    inliers: Optional[np.ndarray]
    reprojection_error_left: float
    reprojection_error_right: float
    num_inliers: int
    ambiguity_margin: float = 0.0     # runner-up score minus winner's
    reason: str = ""


def view_cosine(R, t, n_obj) -> float:
    """
    Cosine of the angle between the outward face normal and the direction from
    the face to the camera centre.

        > 0  face turned toward the camera  (visible, keep)
        < 0  face turned away               (impossible, reject)
        ~ 0  edge-on, the test is degenerate -- reject the frame instead

    (R, t) is the object->camera pose, n_obj the outward face normal in OBJECT
    coordinates. The camera centre is the origin of the camera frame, so the
    face->camera direction is simply -t normalised.
    """
    R = np.asarray(R, np.float64).reshape(3, 3)
    t = np.asarray(t, np.float64).reshape(3)
    n_cam = R @ np.asarray(n_obj, np.float64).reshape(3)
    norm = float(np.linalg.norm(t))
    if norm < _EPS:
        return 0.0
    return float(n_cam @ (-t / norm))


def is_face_visible(R, t, n_obj, min_cos: float = 0.0) -> bool:
    """`min_cos` is a safety margin, expressed as cos(tilt); 0.0 accepts
    anything that is nominally front-facing."""
    if n_obj is None:
        return True
    return view_cosine(R, t, n_obj) > min_cos


def _failed(reason: str = "") -> PoseEstimationResult:
    return PoseEstimationResult(
        success=False, rotation_matrix=np.eye(3), translation_vector=np.zeros((3, 1)),
        rvec=np.zeros((3, 1)), tvec=np.zeros((3, 1)), inliers=None,
        reprojection_error_left=float("inf"), reprojection_error_right=float("inf"),
        num_inliers=0, reason=reason,
    )


class StereoPnPPoseEstimator:
    """
    Stereo PnP for a planar target seen by a RECTIFIED stereo pair (identity
    rotation between the cameras, zero distortion): the right camera is the
    left one translated by t_stereo.

    Hypotheses (IPPE's two planar solutions, SQPnP, EPnP, and the tracker's
    prediction / warm start) are each refined jointly in both views by
    Levenberg-Marquardt on a weighted Huber cost, then ranked by stereo
    reprojection error, inlier count and temporal continuity.
    """

    def __init__(
        self,
        camera_matrix_left: np.ndarray,
        camera_matrix_right: np.ndarray,
        t_stereo: np.ndarray,
        reproj_threshold: float = 4.0,
        min_inliers: int = 5,
        planarity_tol: float = 1e-3,
        huber_scale: float = 3.0,
        face_normal_obj=None,
        min_view_cos: float = 0.0,
    ):
        self.K_left = np.asarray(camera_matrix_left, np.float64)
        self.K_right = np.asarray(camera_matrix_right, np.float64)
        self.t_stereo = np.asarray(t_stereo, np.float64).reshape(3, 1)
        self.reproj_threshold = float(reproj_threshold)
        self.min_inliers = int(min_inliers)
        self.planarity_tol = float(planarity_tol)
        self.huber_scale = float(huber_scale)
        self.face_normal_obj = (None if face_normal_obj is None
                                else np.asarray(face_normal_obj, np.float64).reshape(3))
        self.min_view_cos = float(min_view_cos)

    def _face_visible(self, rvec, tvec) -> bool:
        if self.face_normal_obj is None:
            return True
        R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
        return is_face_visible(R, tvec, self.face_normal_obj, self.min_view_cos)

    # Projection helpers
    @staticmethod
    def _pinhole(P, K):
        """Zero-distortion projection (same arithmetic as cv2.projectPoints)."""
        x = P[:, 0] / P[:, 2]
        y = P[:, 1] / P[:, 2]
        return np.stack([K[0, 0] * x + K[0, 2], K[1, 1] * y + K[1, 2]], axis=1)

    def _errors(self, X, uvL, uvR, rvec, tvec):
        """Per-point reprojection error (px) in the left and right view."""
        R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
        PL = X @ R.T + np.asarray(tvec, np.float64).reshape(1, 3)
        PR = PL + self.t_stereo.reshape(1, 3)
        eL = np.linalg.norm(self._pinhole(PL, self.K_left) - uvL, axis=1)
        eR = np.linalg.norm(self._pinhole(PR, self.K_right) - uvR, axis=1)
        return eL, eR

    def estimate_pose(
        self,
        object_points: np.ndarray,
        uv_left: np.ndarray,
        uv_right: np.ndarray,
        w_left: np.ndarray = None,
        w_right: np.ndarray = None,
        predicted_pose: tuple = None,
    ) -> PoseEstimationResult:
        """
        object_points : (N, 3) model points in the object rest frame
        uv_left/right : (N, 2) pixel coordinates, SAME ordering
        w_left/right  : (N,)   optional positive weights (conf / sigma)
        predicted_pose: optional (R, t) from the temporal tracker, used both
                        as an extra initialisation and as the tie-breaker for
                        the planar mirror ambiguity.
        """
        X = np.ascontiguousarray(np.asarray(object_points, np.float64))
        uvL = np.ascontiguousarray(np.asarray(uv_left, np.float64))
        uvR = np.ascontiguousarray(np.asarray(uv_right, np.float64))
        N = len(X)
        if N < 4 or len(uvL) != N or len(uvR) != N:
            return _failed(f"need >=4 matched points, got {N}")

        wL = np.ones(N) if w_left is None else np.asarray(w_left, np.float64)
        wR = np.ones(N) if w_right is None else np.asarray(w_right, np.float64)
        wL = wL / max(wL.mean(), 1e-9)
        wR = wR / max(wR.mean(), 1e-9)

        hyps = self._initial_hypotheses(X, uvL, predicted_pose)
        if not hyps:
            return _failed("no PnP hypothesis could be computed")

        thr = 2.0 * self.reproj_threshold           # on the summed left + right error
        scored = []
        refined = []          # (R_start, t_start, inlier-mask bytes, rv, tv)
        for rvec, tvec, tag in hyps:
            if tvec is None or not np.isfinite(tvec).all():
                continue
            eL, eR = self._errors(X, uvL, uvR, rvec, tvec)
            comb = eL + eR
            inl = comb < max(thr, 1e-6)
            if inl.sum() < min(self.min_inliers, N):
                inl = comb <= np.partition(comb, min(self.min_inliers, N) - 1)[
                    min(self.min_inliers, N) - 1]
            if inl.sum() < 4:
                continue

            R0, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
            t0 = np.asarray(tvec, np.float64).reshape(3)
            key = inl.tobytes()
            hit = None
            for Rc, tc, kc, rvc, tvc in refined:
                if (kc == key and _geodesic_deg(R0, Rc) < _DEDUP_ROT_DEG
                        and np.linalg.norm(t0 - tc) <= _DEDUP_TRANS_REL * max(np.linalg.norm(tc), _EPS)):
                    hit = (rvc, tvc)
                    break
            if hit is not None:
                rv, tv = hit
            else:
                rv, tv = self._refine(X[inl], uvL[inl], uvR[inl], wL[inl], wR[inl], rvec, tvec)
                refined.append((R0, t0, key, rv, tv))

            # Refinement is unconstrained, so re-test rather than assume the
            # hypothesis stayed on the front-facing side of the boundary.
            if not self._face_visible(rv, tv):
                continue
            eL, eR = self._errors(X, uvL, uvR, rv, tv)
            comb = eL + eR
            inl = comb < max(thr, 1e-6)
            if inl.sum() < 4:
                continue

            rmsL = float(np.sqrt(np.average(eL[inl] ** 2, weights=np.maximum(wL[inl], 1e-6))))
            rmsR = float(np.sqrt(np.average(eR[inl] ** 2, weights=np.maximum(wR[inl], 1e-6))))

            # The right view carries the mirror decision, so it gets full say.
            score = rmsL + rmsR
            score += 0.5 * (N - int(inl.sum()))
            score += self._temporal_cost(rv, tv, predicted_pose)
            scored.append((score, rv, tv, inl, rmsL, rmsR, tag))

        if not scored:
            # "Everything was back-facing" usually means the labelling was the
            # mirrored one, or that face_normal_obj is INVERTED.
            return _failed("all hypotheses rejected"
                           + (" (all back-facing -- check face_normal_obj sign)"
                              if self.face_normal_obj is not None else ""))

        scored.sort(key=lambda s: s[0])
        score, rv, tv, inl, rmsL, rmsR, tag = scored[0]
        margin = float(scored[1][0] - score) if len(scored) > 1 else float("inf")

        if int(inl.sum()) < self.min_inliers:
            return _failed(f"only {int(inl.sum())} inliers (< {self.min_inliers})")

        R, _ = cv2.Rodrigues(rv)
        return PoseEstimationResult(
            success=True, rotation_matrix=R, translation_vector=tv.reshape(3, 1),
            rvec=rv.reshape(3, 1), tvec=tv.reshape(3, 1),
            inliers=np.where(inl)[0], reprojection_error_left=rmsL,
            reprojection_error_right=rmsR, num_inliers=int(inl.sum()),
            ambiguity_margin=margin, reason=tag,
        )

    def _initial_hypotheses(self, X, uvL, predicted_pose):
        """
        Collect every plausible starting pose. For a planar target IPPE
        returns the two mirror solutions; keeping BOTH and letting the right
        camera choose is the fix for the flipping.
        """
        hyps = []
        plane = self._plane_frame(X)

        if plane is not None:
            A, c, Xl = plane
            try:
                n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(
                    np.ascontiguousarray(Xl), np.ascontiguousarray(uvL),
                    self.K_left, None, flags=cv2.SOLVEPNP_IPPE)
                for i in range(int(n_sol)):
                    Rl, _ = cv2.Rodrigues(rvecs[i])
                    R = Rl @ A.T
                    t = tvecs[i].reshape(3, 1) - R @ c.reshape(3, 1)
                    rv, _ = cv2.Rodrigues(R)
                    hyps.append((rv, t, f"ippe{i}"))
            except cv2.error:
                pass

        for flag, name in ((cv2.SOLVEPNP_SQPNP, "sqpnp"), (cv2.SOLVEPNP_EPNP, "epnp")):
            try:
                ok, rv, tv = cv2.solvePnP(X, uvL, self.K_left, None, flags=flag)
                if ok:
                    hyps.append((rv, tv, name))
            except cv2.error:
                pass

        if predicted_pose is not None:
            Rp, tp = predicted_pose
            try:
                ok, rv, tv = cv2.solvePnP(
                    X, uvL, self.K_left, None,
                    cv2.Rodrigues(np.asarray(Rp, np.float64))[0],
                    np.asarray(tp, np.float64).reshape(3, 1),
                    useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    hyps.append((rv, tv, "warmstart"))
            except cv2.error:
                pass
            hyps.append((cv2.Rodrigues(np.asarray(Rp, np.float64))[0],
                         np.asarray(tp, np.float64).reshape(3, 1), "prediction"))

        # Keep only hypotheses that put the object in front of the camera
        # AND turn the interface face toward it.
        return [(rv, tv, tag) for rv, tv, tag in hyps
                if tv is not None and np.isfinite(np.asarray(tv)).all()
                and float(np.asarray(tv).reshape(3)[2]) > 0
                and self._face_visible(rv, tv)]

    def _plane_frame(self, X):
        """Return (A, centroid, X_local) with X_local[:, 2] ~ 0, or None."""
        c = X.mean(axis=0)
        try:
            _, S, Vt = np.linalg.svd(X - c, full_matrices=True)
        except np.linalg.LinAlgError:
            return None
        if S[0] < 1e-12 or S[2] > self.planarity_tol * S[0]:
            return None
        A = Vt.T.copy()
        if np.linalg.det(A) < 0:
            A[:, 2] *= -1.0
        Xl = np.ascontiguousarray((X - c) @ A)
        Xl[:, 2] = 0.0
        return A, c, Xl

    def _refine(self, X, uvL, uvR, wL, wR, rvec, tvec):
        """
        Weighted Huber refinement over BOTH views at once: Levenberg-Marquardt
        on the residual vector [(pi_L - u_L) * w_L, (pi_R - u_R) * w_R] with
        f_scale = huber_scale. Residuals and their exact Jacobians w.r.t.
        (rvec, t) come from two cv2.projectPoints calls (the right camera is
        the left one shifted by t_stereo).
        """
        X = np.ascontiguousarray(np.asarray(X, np.float64))
        w = np.concatenate([np.repeat(wL, 2), np.repeat(wR, 2)])
        obs = np.concatenate([np.asarray(uvL, np.float64).ravel(),
                              np.asarray(uvR, np.float64).ravel()])
        ts = self.t_stereo
        start = (np.asarray(rvec, np.float64).reshape(3, 1),
                 np.asarray(tvec, np.float64).reshape(3, 1))

        def evaluate(p, with_jac):
            rv, tv = p[:3].reshape(3, 1), p[3:].reshape(3, 1)
            z = X @ cv2.Rodrigues(rv)[0][2] + tv[2, 0]          # depth in the left camera
            if np.any(z <= 1e-12) or np.any(z + ts[2, 0] <= 1e-12):
                return None, None
            pL, JL = cv2.projectPoints(X, rv, tv, self.K_left, None)
            pR, JR = cv2.projectPoints(X, rv, tv + ts, self.K_right, None)
            r = (np.concatenate([pL.ravel(), pR.ravel()]) - obs) * w
            if not with_jac:
                return r, None
            return r, np.concatenate([JL[:, :6], JR[:, :6]], axis=0) * w[:, None]

        p0 = np.concatenate([start[0].ravel(), start[1].ravel()])
        p = self._lm(p0, evaluate)
        if p is None:
            return start
        return p[:3].reshape(3, 1).copy(), p[3:].reshape(3, 1).copy()

    def _lm(self, p, evaluate, xtol=1e-8, gtol=1e-8):
        """
        Levenberg-Marquardt (Nielsen damping, Jacobian column-norm scaling) on
        the Huber cost. Curvature is the Huber second derivative (1 inside the
        threshold, 0 outside), the same model scipy's least_squares uses for
        loss="huber". Stops on first-order optimality or a negligible step,
        and on a small decrease only after a nearly undamped step (a tiny,
        heavily damped step far from the optimum must not end the solve).
        Returns the final parameters, or None if the start cannot be evaluated.
        """
        c = self.huber_scale

        def robust_cost(r):
            a = np.abs(r)
            return float(np.sum(np.where(a <= c, 0.5 * r * r, c * a - 0.5 * c * c)))

        def normal_equations(r, J):
            inside = np.abs(r) <= c
            psi = np.where(inside, r, c * np.sign(r))           # Huber gradient weights
            H = J.T @ (J * inside[:, None])
            g = J.T @ psi
            return H, g, float(np.sqrt(np.sum(psi * r))), np.einsum("ij,ij->j", J, J)

        r, J = evaluate(p, True)
        if r is None or not np.all(np.isfinite(r)):
            return None
        F = robust_cost(r)
        H, g, rn, colsq = normal_equations(r, J)
        mu, nu = 1e-3, 2.0
        for _ in range(_LM_MAX_ITER):
            if not np.all(np.isfinite(H)):
                break
            D = np.maximum(colsq, 1e-12)
            if np.max(np.abs(g) / (np.sqrt(D) * rn + 1e-300)) <= gtol:
                break                                                 # converged
            try:
                dp = -np.linalg.solve(H + np.diag(mu * D), g)
            except np.linalg.LinAlgError:
                mu *= nu
                nu *= 2.0
                continue
            if np.linalg.norm(dp) <= xtol * (np.linalg.norm(p) + xtol):
                break                                                 # no further progress possible
            cand = p + dp
            r_new, _ = evaluate(cand, False)
            rho = -1.0
            if r_new is not None and np.all(np.isfinite(r_new)):
                F_new = robust_cost(r_new)
                predicted = 0.5 * float(dp @ (mu * D * dp - g))
                if predicted > 0:
                    rho = (F - F_new) / predicted
            if rho > 0:                                               # accept
                decrease = F - F_new
                p, F = cand, F_new
                if rho > 0.25 and mu <= 1e-2 and decrease <= xtol * F:
                    break
                r, J = evaluate(p, True)
                if r is None:
                    break
                H, g, rn, colsq = normal_equations(r, J)
                mu *= max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                nu = 2.0
            else:                                                     # reject, damp harder
                mu *= nu
                nu *= 2.0
                if mu > 1e16:
                    break
        return p

    @staticmethod
    def _temporal_cost(rvec, tvec, predicted_pose):
        if predicted_pose is None:
            return 0.0
        Rp, tp = predicted_pose
        R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3, 1))
        dR = np.asarray(Rp, np.float64).T @ R
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0)))
        dt = float(np.linalg.norm(np.asarray(tvec).reshape(3) - np.asarray(tp).reshape(3)))
        # Deliberately gentle: this nudges the mirror decision, it must never
        # be able to hold a genuinely moving object in place.
        return 0.04 * ang + 2.0 * dt

    def score_correspondence(self, uv_left, uv_right, object_points, predicted_pose=None) -> float:
        """
        Scorer for StereoRingMatcher's `pose_scorer` hook.

        Deliberately NOT `reprojection_error_left + right`: those are computed
        over INLIERS only, so a wrong labelling that manages to explain just
        five of the ten points scores better than the right one that explains
        all ten. The cost here is a truncated (M-estimator) mean over EVERY
        supplied point in both views, so failing to explain a point costs the
        full clamp instead of being quietly excluded.
        """
        X = np.ascontiguousarray(np.asarray(object_points, np.float64))
        uvL = np.ascontiguousarray(np.asarray(uv_left, np.float64))
        uvR = np.ascontiguousarray(np.asarray(uv_right, np.float64))
        r = self.estimate_pose(X, uvL, uvR, predicted_pose=predicted_pose)
        if not r.success:
            return float("inf")
        eL, eR = self._errors(X, uvL, uvR, r.rvec, r.tvec)
        clamp = 3.0 * self.reproj_threshold
        return float(np.mean(np.minimum(eL, clamp) + np.minimum(eR, clamp)))
