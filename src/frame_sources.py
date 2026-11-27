"""
frame_sources.py
================
Where stereo frames come from. Both sources yield `StereoFrame`s whose
`images` tensor is (2, 3, H, W) uint8 RGB (left, right), in page-locked
(pinned) memory when CUDA is available, so the host->GPU copy is a quarter of
a float32 copy and can run asynchronously.

FolderStereoSource  offline benchmark on rendered/recorded frames. Decodes
                    JPEGs in a background thread (`prefetch` frames ahead),
                    so decoding overlaps the GPU work of the previous frame.
                    The decoded pixels are identical to
                    `pil_to_tensor(Image.open(p).convert('RGB'))`.

ZedStereoSource     live ZED / ZED Mini through the ZED SDK (pyzed). Images are
                    the SDK's RECTIFIED views, and the rectified intrinsics and
                    baseline are read from the camera, so nothing is hard-coded.
                    A grab thread keeps only the NEWEST frame: when processing
                    is slower than the camera, stale frames are dropped rather
                    than queued, which keeps latency bounded.
                    NOTE: written against ZED SDK 4.x but not run here (no
                    camera in the dev environment) -- test it on the rig first.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
from PIL import Image


@dataclass
class StereoFrame:
    index: int
    images: torch.Tensor                 # (2, 3, H, W) uint8 RGB, left then right
    view_model: Optional[dict] = None    # per-frame GT json (offline evaluation only)
    timestamp: float = 0.0               # seconds; capture time when the source knows it


def _pin() -> bool:
    return torch.cuda.is_available()


def _to_chw_u8(img_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img_hwc)).permute(2, 0, 1)


class _Sentinel:
    def __init__(self, exc: Optional[BaseException] = None):
        self.exc = exc


class FolderStereoSource:
    def __init__(self, left_paths: Sequence[str], right_paths: Sequence[str],
                 json_paths: Optional[Sequence[str]] = None, prefetch: int = 4,
                 max_frames: int = 0):
        n = min(len(left_paths), len(right_paths))
        if max_frames:
            n = min(n, int(max_frames))
        self.left_paths = list(left_paths)[:n]
        self.right_paths = list(right_paths)[:n]
        self.json_paths = list(json_paths)[:n] if json_paths else None
        self.prefetch = max(1, int(prefetch))
        self.pin_memory = _pin()

    def __len__(self):
        return len(self.left_paths)

    def image_size(self):
        """(H, W) of the first frame, without decoding it."""
        with Image.open(self.left_paths[0]) as im:
            return im.size[1], im.size[0]

    def load(self, i: int) -> StereoFrame:
        left = np.array(Image.open(self.left_paths[i]).convert('RGB'))
        right = np.array(Image.open(self.right_paths[i]).convert('RGB'))
        if left.shape != right.shape:
            raise ValueError(f"frame {i}: left {left.shape} and right {right.shape} differ")
        buf = torch.empty((2, 3) + left.shape[:2], dtype=torch.uint8, pin_memory=self.pin_memory)
        buf[0].copy_(_to_chw_u8(left))
        buf[1].copy_(_to_chw_u8(right))
        vm = None
        if self.json_paths is not None:
            with open(self.json_paths[i]) as f:
                vm = json.load(f)
        return StereoFrame(index=i, images=buf, view_model=vm, timestamp=time.perf_counter())

    def __iter__(self):
        q: "queue.Queue" = queue.Queue(maxsize=self.prefetch)
        stop = threading.Event()

        def worker():
            try:
                for i in range(len(self)):
                    if stop.is_set():
                        return
                    q.put(self.load(i))
                q.put(_Sentinel())
            except BaseException as e:            # surface decode errors in the main thread
                q.put(_Sentinel(e))

        th = threading.Thread(target=worker, name="frame-prefetch", daemon=True)
        th.start()
        try:
            while True:
                item = q.get()
                if isinstance(item, _Sentinel):
                    if item.exc is not None:
                        raise item.exc
                    return
                yield item
        finally:
            stop.set()

    def close(self):
        pass


class ZedStereoSource:
    """Live rectified stereo from a ZED camera. See the module docstring."""

    def __init__(self, resolution: str = "HD720", fps: int = 30, serial: Optional[int] = None,
                 max_frames: int = 0):
        import pyzed.sl as sl                     # ZED SDK Python API
        self.sl = sl
        self.pin_memory = _pin()
        self.max_frames = int(max_frames)

        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = int(fps)
        init.depth_mode = sl.DEPTH_MODE.NONE      # we only need the rectified images
        init.coordinate_units = sl.UNIT.METER
        if serial is not None:
            init.set_from_serial_number(int(serial))
        self.cam = sl.Camera()
        status = self.cam.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED open failed: {status}")

        calib = self.cam.get_camera_information().camera_configuration.calibration_parameters
        self.K_left = self._K(calib.left_cam)
        self.K_right = self._K(calib.right_cam)
        self.baseline = float(calib.get_camera_baseline())     # metres (coordinate_units)

        self._latest = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._grab_loop, name="zed-grab", daemon=True)
        self._thread.start()

    @staticmethod
    def _K(cam):
        return np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], np.float64)

    def image_size(self):
        res = self.cam.get_camera_information().camera_configuration.resolution
        return int(res.height), int(res.width)

    def _grab_loop(self):
        sl = self.sl
        rt = sl.RuntimeParameters()
        mat_l, mat_r = sl.Mat(), sl.Mat()
        i = 0
        while not self._stop.is_set():
            if self.cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue
            self.cam.retrieve_image(mat_l, sl.VIEW.LEFT)     # rectified, BGRA uint8
            self.cam.retrieve_image(mat_r, sl.VIEW.RIGHT)
            ts = self.cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds() * 1e-9
            left = mat_l.get_data()[:, :, 2::-1]            # BGRA -> RGB
            right = mat_r.get_data()[:, :, 2::-1]
            buf = torch.empty((2, 3) + left.shape[:2], dtype=torch.uint8, pin_memory=self.pin_memory)
            buf[0].copy_(_to_chw_u8(left))
            buf[1].copy_(_to_chw_u8(right))
            with self._cond:
                self._latest = StereoFrame(index=i, images=buf, timestamp=ts)
                self._cond.notify()
            i += 1

    def __iter__(self):
        n = 0
        while not self._stop.is_set():
            with self._cond:
                while self._latest is None and not self._stop.is_set():
                    self._cond.wait(timeout=1.0)
                frame, self._latest = self._latest, None     # take newest, drop older
            if frame is None:
                continue
            yield frame
            n += 1
            if self.max_frames and n >= self.max_frames:
                return

    def close(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.cam.close()
