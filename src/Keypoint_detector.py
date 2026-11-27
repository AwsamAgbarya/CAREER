import sys
import contextlib
from pathlib import Path
import torch

VMAMBA_ROOT = Path('./VMamba').resolve()
sys.path.insert(0, str(VMAMBA_ROOT))
sys.path.insert(0, str(VMAMBA_ROOT / 'segmentation'))

from model import MM_VSSM
from configs.vmamba_tiny_config import model_config as vmamba_config
from utils.model import VmambaSegmentor


class KeypointPredictor:
    """
    VMamba heatmap regressor. Returns sigmoid heatmaps (B, K, H, W) on the
    input device, so post-processing can stay on the GPU.

    On CUDA the forward pass for the pipeline's fixed (batch, 3, size, size)
    input is captured once as a CUDA graph and replayed every frame. The
    network launches ~800 small kernels per forward, so eager execution is
    bound by CPU launch overhead; replay removes it (~18 ms instead of
    28-100 ms on the RTX 4070 laptop, bit-identical output). If capture
    fails on some platform the predictor runs eager (`graph_status` says
    which).
    """

    def __init__(self, weights, num_keypoints = 11, input_size = 256, device = 'cuda', batch = 2):
        self.device        = torch.device(device)
        self.input_size    = input_size
        self.num_keypoints = num_keypoints

        backbone   = MM_VSSM(**vmamba_config).to(self.device)
        self.model = VmambaSegmentor(backbone, num_keypoints).to(self.device)
        ckpt = torch.load(weights, map_location=self.device, weights_only=False)
        # Trainer saves under 'model_state_dict'; fall back for raw state_dict saves
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

        self._graph = None
        self._static_in = None
        self._static_out = None
        if self.device.type == 'cuda':
            self.graph_status = self._build_graph(int(batch))
        else:
            self.graph_status = "eager (not on CUDA)"

    def _infer(self, tensor, cache_enabled = True):
        """Forward pass → sigmoid-activated heatmaps (B, K, H, W)."""
        autocast_ctx = (
            torch.autocast(device_type='cuda', cache_enabled=cache_enabled)
            if self.device.type == 'cuda'
            else contextlib.nullcontext()
        )
        with autocast_ctx:
            return self.model(tensor)

    @torch.no_grad()
    def _build_graph(self, batch):
        try:
            static_in = torch.zeros((batch, 3, self.input_size, self.input_size), device=self.device)
            # Warm up on a side stream (required before capture); this also
            # compiles / autotunes the Triton kernels.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._infer(static_in, cache_enabled=False)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            # Autocast's weight cache must be off while capturing.
            with torch.cuda.graph(graph):
                static_out = self._infer(static_in, cache_enabled=False)
            torch.cuda.synchronize()
        except Exception as e:                     # capture unsupported by some op
            return f"eager (CUDA graph capture failed: {type(e).__name__}: {e})"
        self._graph, self._static_in, self._static_out = graph, static_in, static_out
        return f"CUDA graph (batch {batch})"

    @torch.no_grad()
    def __call__(self, image):
        """image: (B, 3, H, W) float on the model's device -> heatmaps (B, K, H, W)."""
        if self._graph is not None and image.shape == self._static_in.shape:
            self._static_in.copy_(image)
            self._graph.replay()
            # The graph's output buffer is overwritten by the next replay.
            return self._static_out.clone()
        return self._infer(image)
