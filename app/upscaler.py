"""Lightweight RealESRGAN-x2 upscaler. No basicsr/realesrgan dependency."""

from __future__ import annotations

import numpy as np
import torch
from loguru import logger
from PIL import Image
from torch import nn

from app.config import model_root

# ---------------------------------------------------------------------------
# Architecture (RRDBNet) -- matches RealESRGAN_x2plus.pth key names exactly.
# Reference: xinntao/Real-ESRGAN + XPixelGroup/BasicSR basicsr/archs/rrdbnet_arch.py
# ---------------------------------------------------------------------------


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block used inside RRDB."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), dim=1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), dim=1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), dim=1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), dim=1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


def _make_layer(block: type, num_blocks: int, **kwargs) -> nn.Sequential:
    """Build a sequential stack of *block* modules."""
    layers = [block(**kwargs) for _ in range(num_blocks)]
    return nn.Sequential(*layers)


class RRDBNet(nn.Module):
    """RRDBNet for RealESRGAN_x2plus (scale=2, pixel_unshuffle input).

    Architecture:
        pixel_unshuffle(2) -> Conv -> 23xRRDB (residual) -> Conv ->
        Upsample(nearest 2x) -> Conv+LR -> Upsample(nearest 2x) -> Conv+LR ->
        Conv -> Conv

    For scale=2: pixel_unshuffle halves spatial dims (H/2, W/2) and
    quadruples channels (3->12). Two 2x upsamples bring spatial back to H
    and then double to 2H -- net 2x upscale.
    """

    def __init__(
        self,
        num_in_ch: int = 3,
        num_out_ch: int = 3,
        scale: int = 4,
        num_feat: int = 64,
        num_block: int = 23,
        num_grow_ch: int = 32,
    ):
        super().__init__()
        self.scale = scale
        # For scale=2 the input is pixel-unshuffled: channels become 4 * num_in_ch
        in_ch = num_in_ch * (scale**2) if scale in (1, 2) else num_in_ch
        self.conv_first = nn.Conv2d(in_ch, num_feat, 3, 1, 1)
        self.body = _make_layer(
            RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch
        )
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        # Upsample layers
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 2:
            feat = nn.functional.pixel_unshuffle(x, 2)
        elif self.scale == 1:
            feat = nn.functional.pixel_unshuffle(x, 4)
        else:
            feat = x

        feat = self.conv_first(feat)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat

        # Two 2x nearest upsampling stages (for all scales in this checkpoint)
        feat = self.lrelu(
            self.conv_up1(
                nn.functional.interpolate(feat, scale_factor=2, mode="nearest")
            )
        )
        feat = self.lrelu(
            self.conv_up2(
                nn.functional.interpolate(feat, scale_factor=2, mode="nearest")
            )
        )

        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


# ---------------------------------------------------------------------------
def _find_weights() -> str:
    path = model_root() / "upscaler" / "RealESRGAN_x2plus.pth"
    if not path.is_file():
        raise FileNotFoundError(f"Place the optional RealESRGAN weights at {path}")
    return str(path)


class Upscaler:
    """Lightweight RealESRGAN-x2 upscaler with tile-based processing."""

    def __init__(self, device: str, dtype: torch.dtype) -> None:
        weights_path = _find_weights()

        self.model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            scale=2,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
        )

        # Load weights (handle EMA wrapper, 'params' wrapper, and bare state_dict)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        if "params_ema" in state:
            state = state["params_ema"]
        elif "params" in state:
            state = state["params"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

        self.device = device
        self.dtype = dtype
        self.model.to(device)
        if device == "cuda":
            self.model.half()

        logger.info(f"RealESRGAN-x2 model loaded on {device}")

    @torch.inference_mode()
    def upscale(
        self, image: Image.Image, tile_size: int = 512, overlap: int = 32
    ) -> Image.Image:
        """Upscale a PIL RGB image by 2x using tile-based processing."""
        img_np = np.array(image, dtype=np.uint8)  # (H, W, 3) RGB
        h, w = img_np.shape[:2]

        # For small images that fit in a single tile, skip tiling overhead
        if h <= tile_size and w <= tile_size:
            return self._upscale_full(img_np)

        return self._upscale_tiled(img_np, tile_size, overlap)

    def _upscale_full(self, img_np: np.ndarray) -> Image.Image:
        """Upscale an entire image in one forward pass."""
        tensor = _to_tensor(img_np)  # (1, 3, H, W)
        tensor = tensor.to(self.device, non_blocking=True)
        if self.device == "cuda":
            tensor = tensor.half()

        out = self.model(tensor)
        out = out.float().cpu().clamp_(0, 1)
        out_np = (out.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return Image.fromarray(out_np, "RGB")

    def _upscale_tiled(
        self, img_np: np.ndarray, tile_size: int, overlap: int
    ) -> Image.Image:
        """Tile-based upscale for large images (VRAM-efficient)."""
        h, w = img_np.shape[:2]
        scale = 2
        out_h, out_w = h * scale, w * scale

        # Accumulation buffers (float32 for blending)
        output = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight_map = np.zeros((out_h, out_w), dtype=np.float32)

        # Pre-compute 2-D blending weight for a full tile at output resolution
        tile_weight = self._build_tile_weight(tile_size, overlap, scale)

        stride = tile_size - overlap
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                # Source tile boundaries
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                tile = img_np[y:y_end, x:x_end]

                # Pad to tile_size if needed
                pad_h = tile_size - tile.shape[0]
                pad_w = tile_size - tile.shape[1]
                if pad_h > 0 or pad_w > 0:
                    tile = np.pad(
                        tile,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode="reflect",
                    )

                # Upscale tile (2x) — pass numpy directly, _upscale_full returns PIL
                upscaled_tile = self._upscale_full(tile)
                upscaled_np = np.array(upscaled_tile, dtype=np.float32)

                # Destination region in output
                oy_start = y * scale
                ox_start = x * scale
                oy_end = min(oy_start + tile_size * scale, out_h)
                ox_end = min(ox_start + tile_size * scale, out_w)
                ty_end = oy_end - oy_start
                tx_end = ox_end - ox_start

                # Weighted accumulation
                w_slice = tile_weight[:ty_end, :tx_end]
                t_slice = upscaled_np[:ty_end, :tx_end]
                output[oy_start:oy_end, ox_start:ox_end] += (
                    t_slice * w_slice[:, :, np.newaxis]
                )
                weight_map[oy_start:oy_end, ox_start:ox_end] += w_slice

        # Normalise
        weight_map = np.maximum(weight_map, 1e-8)
        output = (output / weight_map[:, :, np.newaxis]).astype(np.uint8)
        return Image.fromarray(output, "RGB")

    @staticmethod
    def _build_tile_weight(tile_size: int, overlap: int, scale: int) -> np.ndarray:
        """Build 2-D smoothstep blending weight at output resolution."""
        inner = tile_size - 2 * overlap
        if inner < 1:
            return np.ones((tile_size * scale, tile_size * scale), dtype=np.float32)

        # 1-D smoothstep weight at input resolution
        col_w = np.ones(tile_size, dtype=np.float32)
        for i in range(overlap):
            t = i / max(overlap - 1, 1)
            col_w[i] = t * t * (3.0 - 2.0 * t)
        for i in range(overlap):
            t = i / max(overlap - 1, 1)
            col_w[tile_size - overlap + i] = 1.0 - t * t * (3.0 - 2.0 * t)

        # Upscale 1-D weight to output resolution and outer-product to 2-D
        row_up = np.repeat(col_w, scale)
        col_up = np.repeat(col_w, scale)
        weight = row_up[:, np.newaxis] * col_up[np.newaxis, :]
        return weight.astype(np.float32)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> (1, 3, H, W) float32 [0, 1]."""
    tensor = torch.from_numpy(img_np.astype(np.float32) / 255.0)
    return tensor.permute(2, 0, 1).unsqueeze(0)
