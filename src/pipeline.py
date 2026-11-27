"""
Stereo 6-DoF pose estimation for the docking-cube interface.

Per synchronised stereo pair the pipeline detects and crops the interface,
regresses 11 keypoint heatmaps (10 coplanar face holes + face centre), labels
them by the asymmetric largest-angular-gap pattern, filters outliers jointly
across both views, solves PnP against the rest-frame 3D model, resolves the
planar two-fold (mirror) ambiguity against the right camera, and reports the
object pose in the LEFT camera optical frame.

The per-frame work is split in two:
  FRONT END (GPU)  frame -> upload -> YOLO crop -> VMamba heatmaps (CUDA
                   graph) -> heatmap post-processing, all on the GPU; only
                   the small RingDetections are copied back to the CPU.
  BACK END  (CPU)  ring matching -> stereo PnP -> temporal tracker.

═══════════════════════════════════════════════════════════════════════════
INPUTS  — data and priors that must exist before a run
═══════════════════════════════════════════════════════════════════════════
1. STEREO IMAGES          --source folder (default):
                          <data-dir>/left/*_rgb.jpeg
                          <data-dir>/right/*_rgb.jpeg
   Sorted lexicographically and paired by position: both folders must hold
   the same frames in the same order. Native 1280x720 RGB.
                          --source zed: live rectified frames from a ZED
                          camera (ZED SDK / pyzed); see frame_sources.py.

2. 3D OBJECT MODEL        <meta-dir>/object_keypoints.json
   {"1".."11": {"x":…, "y":…, "z":…}} in the object REST frame, metres.
     ids 1-10 : face holes. Forced coplanar at their mean z, so the face
                plane is the model's z = const plane and +Z is the face
                normal. The mirror resolver assumes this.
     id 11    : face centre — PnP anchor, axis origin, heatmap channel 11.
   Keypoint id k must correspond to heatmap channel k; the pipeline pairs
   2D detections to 3D model points by index.

3. CAMERA INTRINSICS      K_left, K_right — full-frame 3x3 pinhole, zero
   (prior)                distortion (rectified). Folder source: --fx --fy
                          --cx --cy (defaults 800 / 800 / 640 / 360, the
                          renderer's). ZED source: read from the camera's
                          rectified calibration. The crop is a pure
                          principal-point shift (fixed-size square crop, no
                          resize) so fx/fy are never rescaled.

4. STEREO EXTRINSICS      Rectified rig: identity rotation, t_stereo =
   (prior)                [-baseline, 0, 0]. Folder: --baseline (default 1.0,
                          the renderer's). ZED: read from the camera. Must be
                          in the same units as the 3D model: the mirror
                          disambiguation scores hypotheses in the right view,
                          so a wrong baseline silently degrades it.

5. NETWORK WEIGHTS        --yolo-weights    YOLOv8-seg interface detector
                          --vmamba-weights  11-channel heatmap regressor,
                                            trained at --crop-size crops
                                            (the two must match).

6. FACE NORMAL            --face-normal-z +1 / -1: direction of the OUTWARD
                          face normal along the object Z axis. Resolves the
                          180 deg mirror ambiguity -- get it wrong and every
                          pose flips.

7. OPTIONAL
   <meta-dir>/*_params.json   per-frame ground truth: object_rotation_matrix,
       object_rotation_z_deg, left_w2c_base, right_w2c_base. Read ONLY in
       verbose / evaluation runs. Not required in realtime.
   --rest-pose-json  {"R": 3x3, "t": [x,y,z]} — docked pose of the object in
       the LEFT-camera frame. A one-time station calibration constant, not
       re-estimated per frame. Enables the relative-motion-to-rest output.

═══════════════════════════════════════════════════════════════════════════
OUTPUTS
═══════════════════════════════════════════════════════════════════════════
all modes
  <output-dir>/pose_log.json   one record per solved frame:
      frame, R_cam_left (3x3), t_cam_left (3,) metres, quat_xyzw and — when
      a rest pose was supplied — relative_to_rest {rotation_axis,
      rotation_angle_deg, translation_vector, translation_magnitude}.
      R/t are the object pose in the TRUE uncropped left-camera optical
      frame (crop-invariant).
      <output-dir> defaults to <data-dir>/output (folder) or ./output (zed).
evaluation + verbose
  <output>/evaluation_results.csv, evaluation_summary.txt
verbose only
  --video-out .mp4                  full-frame axis overlay + HUD
  <output>/view_XXXX_fullframe.png, view_XXXX_heatmaps.png
timing + evaluation
  per-stage latency table (mean / median / p95 ms, CUDA-synced),
  end-to-end latency and throughput

Frames with no detection, a failed PnP, too few surviving keypoints, or a
reprojection error above --max-reproj-px emit no record and reset the
temporal trackers (PnP warm start, gap hysteresis, flip continuity).

═══════════════════════════════════════════════════════════════════════════
RUN MODES  (--mode)
═══════════════════════════════════════════════════════════════════════════
  production : pose only. No GT read, no plots, no video, no prints.
  timing     : production compute path + per-stage timing.
  evaluation : timing + GT evaluation report.
  verbose    : evaluation + per-frame plots, video and prints.
"""

import os
import cv2
import glob
import argparse
from dataclasses import dataclass
from time import perf_counter as now
from typing import Optional

import json
import numpy as np
import torch
from torch.nn.functional import pad

from interface_detector import InterfaceDetector
from Keypoint_detector import KeypointPredictor

from heatmap_processing import HeatmapProcessor, RingDetections
from stereo_keypoint_filter import StereoRingMatcher, MatchResult
from pose_predictor import StereoPnPPoseEstimator, PoseEstimationResult
from temporal import PoseTracker, quality_from_result
from evaluation import PoseEvaluator, wrap_deg, StageTimer, Mode
from frame_builder import to_se3, build_pose_record
from frame_sources import FolderStereoSource, StereoFrame


def parse_args():
    p = argparse.ArgumentParser(description='Pose estimation pipeline')
    p.add_argument('--data-dir', help='dir containing "left" and "right" (folder source)')
    p.add_argument('--face-normal-z', type=float, default=None,
                   help='+1 or -1: direction of the OUTWARD face normal along the object Z axis')
    p.add_argument('--mode', choices=[m.value for m in Mode], default=Mode.PRODUCTION.value)
    p.add_argument('--source', choices=['folder', 'zed'], default='folder')
    p.add_argument('--output-dir', default=None, help='default: <data-dir>/output (folder) or ./output (zed)')
    p.add_argument('--meta-dir', default="./renders/meta_data")
    p.add_argument('--yolo-weights', default="./checkpoints/finetuned/yolov8s-seg-finetuned/weights/best.pt")
    p.add_argument('--vmamba-weights', default="./checkpoints/finetuned/vmamba_heat_compound2/best.pt")
    p.add_argument('--crop-size', default=256, type=int)
    p.add_argument('--video-out', default='./renders/test/output/realtime_track.mp4')
    p.add_argument('--video-fps', default=24.0, type=float)
    p.add_argument('--rest-pose-json', default=None)
    p.add_argument('--max-frames', type=int, default=0, help='stop after this many frames (0 = all)')

    # ---- camera priors (folder source; the ZED source reads its own) ------
    p.add_argument('--fx', type=float, default=800.0)
    p.add_argument('--fy', type=float, default=800.0)
    p.add_argument('--cx', type=float, default=640.0)
    p.add_argument('--cy', type=float, default=360.0)
    p.add_argument('--baseline', type=float, default=1.0, help='stereo baseline, same units as the 3D model')
    p.add_argument('--zed-resolution', default='HD720')
    p.add_argument('--zed-fps', type=int, default=30)
    p.add_argument('--zed-serial', type=int, default=None)

    # ---- robustness knobs ------------------------------------------------
    p.add_argument('--max-reproj-px', type=float, default=5.0, help='reject the frame above this stereo reprojection RMS')
    p.add_argument('--max-rot-step-deg', type=float, default=20.0, help='largest per-frame rotation the object can make; the temporal gate rejects anything bigger')
    p.add_argument('--max-trans-step', type=float, default=0.1, help='same for translation, in model units (m)')
    return p.parse_args()


# =========================================================================== #
# Per-frame containers
# =========================================================================== #

@dataclass
class FrontEndResult:
    frame_idx: int
    t_start: float                              # when the frame reached the front end
    view_model: Optional[dict] = None
    detected: bool = False
    det: Optional[RingDetections] = None        # on the CPU
    K_left: Optional[np.ndarray] = None         # crop intrinsics
    K_right: Optional[np.ndarray] = None
    crop_offsets: tuple = (0.0, 0.0, 0.0, 0.0)  # cx_off_L, cy_off_L, cx_off_R, cy_off_R
    inp: Optional[torch.Tensor] = None          # padded full frames (video overlay only)


@dataclass
class BackEndOutput:
    frame_idx: int
    status: str = ""                 # ok | no_detection | no_labelling | pnp_rejected | temporal_rejected
    match: Optional[MatchResult] = None
    result: Optional[PoseEstimationResult] = None
    R_cam_left: Optional[np.ndarray] = None
    t_cam_left: Optional[np.ndarray] = None
    gate_reason: str = ""
    backfacing: bool = False


def _pad_to_32(inp):
    s = inp.shape
    if (s[2] / 32) % 1 or (s[3] / 32) % 1:
        inp = pad(inp, (0, int(((s[3] // 32) + 1 - (s[3] / 32)) * 32) % 32,
                        0, int(((s[2] // 32) + 1 - (s[2] / 32)) * 32) % 32), 'circular')
    return inp


# =========================================================================== #
# Front end (GPU)
# =========================================================================== #

class FrontEnd:
    def __init__(self, detector, predictor, processor, device, crop_size,
                 K_left_np, K_right_np, timer, verbose=False, keep_inputs=False, output_dir=None):
        self.detector = detector
        self.predictor = predictor
        self.processor = processor
        self.device = device
        self.half_hw = crop_size // 2
        self.K_left_np = K_left_np
        self.K_right_np = K_right_np
        self.timer = timer
        self.verbose = verbose
        self.keep_inputs = keep_inputs
        self.output_dir = output_dir
        # uint8 -> [0, 1] float lookup table, computed on the CPU exactly as
        # `x.float() / 255.0`. On the GPU, dividing by a Python scalar is done
        # as a multiplication by 1/255, which differs in the last bit; the
        # table keeps the network inputs bit-identical to a CPU conversion.
        self._u8_to_float = (torch.arange(256, dtype=torch.float32) / 255.0).to(device)

    def crop_intrinsics(self, centers):
        """Pure principal-point shift of the full-frame intrinsics for the crops."""
        cx_off_L = float(centers[0][1]) - self.half_hw
        cy_off_L = float(centers[0][0]) - self.half_hw
        cx_off_R = float(centers[1][1]) - self.half_hw
        cy_off_R = float(centers[1][0]) - self.half_hw
        KL, KR = self.K_left_np, self.K_right_np
        K_left = np.array([[KL[0, 0], 0, KL[0, 2] - cx_off_L],
                           [0, KL[1, 1], KL[1, 2] - cy_off_L],
                           [0, 0, 1]], np.float64)
        K_right = np.array([[KR[0, 0], 0, KR[0, 2] - cx_off_R],
                            [0, KR[1, 1], KR[1, 2] - cy_off_R],
                            [0, 0, 1]], np.float64)
        return K_left, K_right, (cx_off_L, cy_off_L, cx_off_R, cy_off_R)

    def warmup(self, image_hw):
        """One detector pass at the real input shape (cuDNN/ultralytics set-up)."""
        H, W = image_hw
        self.detector(_pad_to_32(torch.zeros((2, 3, H, W), device=self.device)))
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

    def __call__(self, frame: StereoFrame, t_start: float) -> FrontEndResult:
        i = frame.index
        fe = FrontEndResult(frame_idx=i, t_start=t_start, view_model=frame.view_model)
        timer = self.timer

        # Upload uint8 (4x smaller than float32), convert on the GPU.
        with timer.stage("preprocess"):
            u8 = frame.images.to(self.device, non_blocking=True)
            inp = _pad_to_32(self._u8_to_float[u8.long()])
        if self.keep_inputs:
            fe.inp = inp

        # Detect the interface via Yolo
        with timer.stage("detection"):
            cropped_img, centers = self.detector(inp)
        if centers is None or centers[0] is None or centers[1] is None:
            return fe
        fe.detected = True
        fe.K_left, fe.K_right, fe.crop_offsets = self.crop_intrinsics(centers)

        # Heatmap inference via VMamba (output stays on the GPU)
        with timer.stage("heatmap_inference"):
            heatmaps = self.predictor(cropped_img)

        # Heatmap processing on the GPU; only the small results go to the CPU.
        with timer.stage("heatmap_processing"):
            fe.det = self.processor(heatmaps, _build_reasons=self.verbose).to("cpu")
        if self.verbose:
            fe.det.plot(cropped_img, os.path.join(self.output_dir, f'view_{i:04d}_heatmaps.png'))
        return fe


# =========================================================================== #
# Back end (CPU): ring matching -> PnP -> tracker
# =========================================================================== #

class BackEnd:
    def __init__(self, model_np, estimator, matcher, tracker, timer, max_reproj_px):
        self.model_np = model_np
        self.center_3d = model_np[10]
        self.estimator = estimator
        self.matcher = matcher
        self.tracker = tracker
        self.timer = timer
        self.max_reproj_px = float(max_reproj_px)

    def __call__(self, fe: FrontEndResult) -> BackEndOutput:
        out = BackEndOutput(frame_idx=fe.frame_idx)
        if not fe.detected:
            self.tracker.miss()
            out.status = "no_detection"
            return out

        estimator, matcher, tracker, timer = self.estimator, self.matcher, self.tracker, self.timer
        estimator.K_left = fe.K_left
        estimator.K_right = fe.K_right
        det = fe.det

        # Estimated temporal movement
        predicted = tracker.predict()

        # Ring matching
        with timer.stage("ring_matching"):
            # PnP based Scorer to evaluate degenerate cases for better matching
            def _scorer(uL, uR, mi):
                return estimator.score_correspondence(uL, uR, self.model_np[mi], predicted_pose=predicted)
            match = matcher(det, pose_scorer=_scorer)
        out.match = match
        if not match.ok:
            matcher.commit(match)
            tracker.miss()
            out.status = "no_labelling"
            return out

        # Labelled points (+ the face centre)
        object_pts = np.vstack([self.model_np[match.model_idx], self.center_3d])
        uv_left = np.vstack([match.uv_left, det.center[0]])
        uv_right = np.vstack([match.uv_right, det.center[1]])
        w_left = np.concatenate([match.w_left, [det.center_weights()[0]]])
        w_right = np.concatenate([match.w_right, [det.center_weights()[1]]])

        # PnP Estimation
        with timer.stage("pnp_estimation"):
            result = estimator.estimate_pose(object_pts, uv_left, uv_right, w_left, w_right,
                                             predicted_pose=predicted)
        out.result = result
        bad = (not result.success or max(result.reprojection_error_left,
                                          result.reprojection_error_right) > self.max_reproj_px)
        if bad:
            out.backfacing = "back-facing" in (result.reason or "")
            matcher.commit(type(match)(ok=False))
            tracker.miss()
            out.status = "pnp_rejected"
            return out

        # Temporal gating + smoothing (pose in the uncropped left camera frame)
        tout = tracker.update(result.rotation_matrix.astype(np.float64),
                              result.translation_vector.reshape(3, 1).astype(np.float64),
                              quality_from_result(result))
        out.gate_reason = tout.reason

        # A gated-out frame is a detection failure, not a pose. Don't let it poison the matcher's continuity prior.
        matcher.commit(match if tout.accepted else type(match)(ok=False))
        if not tout.accepted:
            out.status = "temporal_rejected"
            return out
        out.status = "ok"
        out.R_cam_left, out.t_cam_left = tout.R, tout.t
        return out


# =========================================================================== #

def main():
    args = parse_args()
    mode = Mode(args.mode)

    verbose = (mode == Mode.VERBOSE)
    evaluate = (mode in (Mode.VERBOSE, Mode.EVALUATION))
    write_video = verbose
    use_gt = evaluate
    chatty = (mode != Mode.PRODUCTION)
    timer = StageTimer(mode)

    # ---- frame source and camera priors ------------------------------------
    if args.source == 'folder':
        if not args.data_dir or not os.path.exists(args.data_dir):
            raise FileNotFoundError("Data directory does not exist")
        for f in ('left', 'right'):
            if not os.path.exists(os.path.join(args.data_dir, f)):
                raise FileNotFoundError("Data directory does not contain left / right")
        left_images = sorted(glob.glob(f'{args.data_dir}/left/*_rgb.jpeg'))
        right_images = sorted(glob.glob(f'{args.data_dir}/right/*_rgb.jpeg'))
        json_files = sorted(glob.glob(f'{args.meta_dir}/*_params.json')) if use_gt else None
        source = FolderStereoSource(left_images, right_images, json_files, max_frames=args.max_frames)
        K_left_np = np.array([[args.fx, 0.0, args.cx], [0.0, args.fy, args.cy], [0.0, 0.0, 1.0]])
        K_right_np = K_left_np.copy()
        baseline = args.baseline
        output_dir = args.output_dir or os.path.join(args.data_dir, 'output')
    else:
        from frame_sources import ZedStereoSource
        if use_gt:
            raise ValueError("the zed source has no ground truth: use --mode production or timing")
        source = ZedStereoSource(args.zed_resolution, args.zed_fps, args.zed_serial,
                                 max_frames=args.max_frames)
        K_left_np, K_right_np, baseline = source.K_left, source.K_right, source.baseline
        output_dir = args.output_dir or './output'
        print(f"[pipeline] ZED intrinsics L fx={K_left_np[0,0]:.2f} cx={K_left_np[0,2]:.2f} "
              f"cy={K_left_np[1,2]:.2f} | baseline {baseline:.5f} m")
    os.makedirs(output_dir, exist_ok=True)
    t_stereo = np.array([[-baseline], [0.0], [0.0]])

    # 3D rest-frame model
    obj_model = json.load(open(args.meta_dir + '/object_keypoints.json'))
    ids = [str(k) for k in range(1, 12)]
    kp_rest = torch.tensor([[obj_model[i]['x'], obj_model[i]['y'], obj_model[i]['z']]
                            for i in ids], dtype=torch.float64)
    # Force ALL eleven points coplanar, centre included.
    kp_rest[:, 2] = kp_rest[:-1, 2].mean()
    model_np = kp_rest.numpy().astype(np.float64)          # (11, 3)
    center_3d_rest_np = model_np[10]
    ring_xy = model_np[:10, :2] - center_3d_rest_np[:2]    # (10, 2) face-plane coords

    # Rest pose loading
    T_cam_rest = None
    if args.rest_pose_json:
        rest = json.load(open(args.rest_pose_json))
        T_cam_rest = to_se3(np.array(rest['R'], np.float64),  np.array(rest['t'], np.float64).reshape(3, 1))

    # Face-normal convention (resolves the 180 deg mirror ambiguity)
    face_normal_obj = None
    if args.face_normal_z is not None and abs(args.face_normal_z) > 0.5:
        face_normal_obj = np.array([0.0, 0.0, float(np.sign(args.face_normal_z))])
    else:
        print("[pipeline] WARNING: no --face-normal-z given. The 180 deg mirror ambiguity of the hole pattern will NOT be resolved")

    recorder = None
    if write_video:
        from realtime_visualizer import render_full_frame_pose, VideoRecorder
        os.makedirs(os.path.dirname(args.video_out) or '.', exist_ok=True)
        recorder = VideoRecorder(args.video_out, fps=args.video_fps)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Models
    detector = InterfaceDetector(weights_path=args.yolo_weights, device=device, crop_size=args.crop_size)
    predictor = KeypointPredictor(weights=args.vmamba_weights, num_keypoints=11, device=device,
                                  input_size=args.crop_size)
    if chatty:
        print(f"[pipeline] VMamba: {predictor.graph_status}")
    # Post-processing, matching, PnP, tracking
    processor = HeatmapProcessor()
    matcher = StereoRingMatcher(ring_xy)
    estimator = StereoPnPPoseEstimator(
        camera_matrix_left=K_left_np.copy(), camera_matrix_right=K_right_np.copy(),
        t_stereo=t_stereo, reproj_threshold=args.max_reproj_px, min_inliers=5,
        face_normal_obj=face_normal_obj,
    )
    tracker = PoseTracker(max_rot_step_deg=args.max_rot_step_deg, max_trans_step=args.max_trans_step)
    evaluator = PoseEvaluator(output_dir) if evaluate else None

    front = FrontEnd(detector, predictor, processor, device, args.crop_size, K_left_np, K_right_np,
                     timer, verbose=verbose, keep_inputs=write_video, output_dir=output_dir)
    back = BackEnd(model_np, estimator, matcher, tracker, timer, args.max_reproj_px)
    front.warmup(source.image_size())

    pose_log = []
    n_backfacing = 0          # frames lost to the visibility constraint
    n_frames = 0
    frames = iter(source)
    try:
        while True:
            with timer.stage("load_frame"):
                frame = next(frames, None)
            if frame is None:
                break
            fe = front(frame, t_start=now())
            out = back(fe)
            n_frames += 1
            i = fe.frame_idx
            view_model = fe.view_model
            cx_off_L, cy_off_L, cx_off_R, cy_off_R = fe.crop_offsets

            if out.status != "ok":
                if chatty:
                    if out.status == "no_detection":
                        print(f"No detection in frame {i}")
                    elif out.status == "no_labelling":
                        print(f"Frame {i}: no consistent labelling ({out.match.reason})")
                    elif out.status == "pnp_rejected":
                        r = out.result
                        why = r.reason or f"reproj {max(r.reprojection_error_left, r.reprojection_error_right):.2f}px"
                        print(f"Frame {i}: PnP rejected ({why})")
                    else:
                        print(f"Frame {i}: temporal gate rejected ({out.gate_reason})")
                n_backfacing += int(out.backfacing)
                if evaluate:
                    evaluator.add_skipped_frame(i)
                timer.frame_done(now() - fe.t_start)
                continue

            R_cam_left, t_cam_left = out.R_cam_left, out.t_cam_left
            result, match = out.result, out.match

            # Pose logging
            with timer.stage("pose_logging"):
                record, rel_motion = build_pose_record(i, R_cam_left, t_cam_left, T_cam_rest)
                pose_log.append(record)
            timer.frame_done(now() - fe.t_start)

            # Evaluation against ground truth
            if evaluate:
                with timer.stage("evaluation_metrics"):
                    left_w2c = np.array(view_model['left_w2c_base'], np.float64)
                    R_c2w_left = np.linalg.inv(left_w2c)[:3, :3]
                    R_obj_est = R_c2w_left @ R_cam_left
                    theta_z_est = np.degrees(np.arctan2(R_obj_est[1, 0], R_obj_est[0, 0]))
                    cam_pos_est = -(R_cam_left.T @ t_cam_left).flatten()
                    cam_pos_world_est = R_obj_est @ cam_pos_est
                    r = np.linalg.norm(cam_pos_world_est)
                    theta = np.degrees(np.arccos(np.clip(cam_pos_world_est[2] / r, -1, 1)))
                    phi = np.degrees(np.arctan2(cam_pos_world_est[1], cam_pos_world_est[0]))
                    evaluator.add_frame(frame_idx=i, pnp_result=result, view_model=view_model,
                        R_obj_est=R_obj_est, theta_z_est=theta_z_est,
                        r=r, theta=theta, phi=phi,
                        t_cam_est=t_cam_left)
                if verbose:
                    gt_err = _gt_keypoint_error(view_model, model_np, K_left_np, K_right_np, match, cx_off_L, cy_off_L, cx_off_R, cy_off_R)
                    if gt_err is not None:
                        print(f"  frame {i}: n={match.n} matched, "
                              f"kp err L/R = {gt_err[0]:.2f}/{gt_err[1]:.2f} px, "
                              f"hom rms L/R = {match.rms_left:.2f}/{match.rms_right:.2f} px, "
                              f"theta_z err = {abs(wrap_deg(theta_z_est - view_model['object_rotation_z_deg'])):.2f} deg")

            # Visualization
            if write_video:
                frame_bgr = render_full_frame_pose(
                    image_tensor_full=fe.inp[0].cpu(), R_cam=R_cam_left, t_cam=t_cam_left,
                    K_full=K_left_np, center_3d=center_3d_rest_np,
                    crop_bbox_xyxy=(cx_off_L, cy_off_L,
                                    cx_off_L + args.crop_size, cy_off_L + args.crop_size),
                    frame_idx=i, fps_est=1.0 / max(now() - fe.t_start, 1e-6),
                    reproj_err_left=result.reprojection_error_left,
                    num_inliers=result.num_inliers, rel_motion=rel_motion)
                recorder.write(frame_bgr)
                cv2.imwrite(os.path.join(output_dir, f'view_{i:04d}_fullframe.png'), frame_bgr)
    except KeyboardInterrupt:
        print("[pipeline] interrupted, writing outputs")
    finally:
        source.close()

    if recorder is not None:
        recorder.close()
        print(f"Wrote realtime tracking video to {args.video_out}")

    with open(os.path.join(output_dir, 'pose_log.json'), 'w') as f:
        json.dump(pose_log, f, indent=2)

    N = max(n_frames, 1)
    if n_backfacing:
        rate = n_backfacing / N
        print(f"[pipeline] {n_backfacing}/{N} frames ({rate:.1%}) rejected because "
              f"every pose hypothesis was back-facing.")
        if rate > 0.3:
            print("[pipeline] That rate is high enough to suspect face_normal_obj "
                  "is INVERTED. An inverted sign keeps the flipped pose and "
                  "rejects the correct one, while reporting excellent "
                  "reprojection errors throughout.")
    timer.report()
    if evaluate:
        evaluator.write_report()


def _gt_keypoint_error(view_model, model_np, K_left, K_right, match,
                       cx_off_L, cy_off_L, cx_off_R, cy_off_R):
    """
    Verbose diagnostic: mean pixel error between the matched detections and
    the GT projections of the SAME model indices. This tells you directly
    whether a bad frame was a detection problem or a labelling problem.
    """
    try:
        R_obj = np.array(view_model['object_rotation_matrix'], np.float64)
        wl = np.array(view_model['left_w2c_base'], np.float64)
        wr = np.array(view_model['right_w2c_base'], np.float64)
    except (KeyError, TypeError):
        return None

    X = np.c_[model_np @ R_obj.T, np.ones(len(model_np))]

    def proj(w2c, K, ox, oy):
        c = X @ w2c.T
        c = c[:, :3] / c[:, 3:]
        c = c @ K.T
        uv = c[:, :2] / c[:, 2:]
        return uv - np.array([ox, oy])            # full-image -> crop pixels

    idx = np.asarray(match.model_idx, np.int64)
    gt_L = proj(wl, K_left, cx_off_L, cy_off_L)[idx]
    gt_R = proj(wr, K_right, cx_off_R, cy_off_R)[idx]
    return (float(np.linalg.norm(match.uv_left - gt_L, axis=1).mean()),
            float(np.linalg.norm(match.uv_right - gt_R, axis=1).mean()))


if __name__ == '__main__':
    main()
