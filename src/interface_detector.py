import torch
from pathlib import Path
from ultralytics import YOLO
import torch.nn.functional as F


class InterfaceDetector:
    """
    YOLOv8-seg detector that finds the interface front face and crops both
    views around it.

    The crop centre is an intensity-weighted centroid restricted to the
    predicted mask: it only looks at pixels the mask says belong to the
    object, and within that region it up-weights the bright (front-facing)
    pixels and down-weights the dark (edge-on) ones. This keeps the crop
    centred on the visual front of the object even when the mask itself is
    skewed at shallow viewing angles. A `crop_size` square is cut around that
    centre (zero-padded at the image border) and background pixels outside the
    mask are zeroed.
    """

    def __init__(self, weights_path, device='cuda', conf_threshold=0.1, crop_size=256):
        """
        Args:
            weights_path (str or Path): YOLO weights file (.pt)
            device (str): 'cuda' or 'cpu' (FP16 is used on CUDA)
            conf_threshold (float): detection confidence threshold. Kept low on
                purpose: a missed detection costs the frame, a spurious one is
                filtered downstream.
            crop_size (int): side length of the square crop
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.conf_threshold = conf_threshold
        self.half = (str(self.device) != 'cpu')
        self.crop_size = int(crop_size)

        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        print(f"Loading YOLO model from {weights_path}...")
        self.model = YOLO(str(weights_path))
        self.model.to(self.device)
        # FP16 comes from predict(half=True), which converts the network once.

    @staticmethod
    def _to_luminance(image_chw):
        """[C, H, W] RGB (or grey) image -> [H, W] Rec. 601 luma."""
        img = image_chw.float()
        if img.shape[0] == 1:
            return img[0]
        r, g, b = img[0], img[1], img[2]
        return 0.299 * r + 0.587 * g + 0.114 * b

    def _intensity_weighted_center(self, image_chw, mask_hw):
        """
        Brightness-weighted centroid restricted to the mask (background pixels
        never vote). Brightness is normalised to [0, 1] inside the mask, so the
        result is independent of exposure. Falls back to the plain mask
        centroid when the mask region has (almost) uniform brightness.

        Returns (center_y, center_x) as ints.
        """
        mask_bool = mask_hw.to(torch.bool)
        y_coords, x_coords = torch.where(mask_bool)
        fallback = (int(torch.mean(y_coords.float()).item()), int(torch.mean(x_coords.float()).item()))

        masked_vals = self._to_luminance(image_chw).to(mask_bool.device)[mask_bool]
        if masked_vals.numel() == 0:
            return fallback
        v_min, v_max = masked_vals.min(), masked_vals.max()
        if (v_max - v_min) <= 1e-6:
            return fallback
        weights = (masked_vals - v_min) / (v_max - v_min)
        weight_sum = weights.sum()
        if weight_sum <= 1e-6:
            return fallback
        com_y = (y_coords.float() * weights).sum() / weight_sum
        com_x = (x_coords.float() * weights).sum() / weight_sum
        return int(com_y.item()), int(com_x.item())

    def __call__(self, image):
        """
        Args:
            image (torch.Tensor): [B, C, H, W] in [0, 1], H and W multiples of 32

        Returns:
            crops   [B, C, crop_size, crop_size] with background set to 0
            centers list of (com_y, com_x) per image
            (None, None) if any image has no detection
        """
        b, c, h, w = image.shape
        results = self.model.predict(
            image, conf=self.conf_threshold, device=self.device, verbose=False,
            agnostic_nms=True, max_det=1, half=self.half)

        half_size = self.crop_size // 2
        crops, centers = [], []
        for batch_idx in range(b):
            result = results[batch_idx]
            if len(result.boxes) == 0:
                return None, None
            mask = (result.masks[0].data[0] > 0.5).to(torch.uint8)
            if mask.sum() == 0:
                return None, None
            # YOLO masks can come at a different resolution than the input.
            if mask.shape[-2:] != (h, w):
                mask = F.interpolate(mask[None, None].float(), size=(h, w),
                                     mode='nearest')[0, 0].to(torch.uint8)

            com_y, com_x = self._intensity_weighted_center(image[batch_idx], mask)
            centers.append((com_y, com_x))

            # Crop with bounds checking, then zero-pad back to crop_size.
            y1, y2 = max(0, com_y - half_size), min(h, com_y + half_size)
            x1, x2 = max(0, com_x - half_size), min(w, com_x + half_size)
            crop_img = image[batch_idx, :, y1:y2, x1:x2]
            crop_mask = mask[y1:y2, x1:x2]
            pad = (max(0, half_size - com_x), max(0, (com_x + half_size) - w),
                   max(0, half_size - com_y), max(0, (com_y + half_size) - h))
            if any(pad):
                crop_img = F.pad(crop_img, pad, mode='constant', value=0)
                crop_mask = F.pad(crop_mask[None, None], pad, mode='constant', value=0)[0, 0]
            crop_img = crop_img[:, :self.crop_size, :self.crop_size].to(self.device)
            crop_mask = crop_mask[:self.crop_size, :self.crop_size].to(self.device)
            crops.append(crop_img * crop_mask.unsqueeze(0))

        return torch.stack(crops, dim=0), centers
