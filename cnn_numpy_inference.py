"""
Lightweight pure-NumPy inference engine for the trained NVIDIA DAVE-2 CNN.
Allows running exact trained PyTorch weights inside NVIDIA Isaac Sim without
loading a second CUDA context alongside Isaac Sim's RTX Hydra renderer.
"""

from __future__ import annotations

import numpy as np


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(x))


def _conv2d_valid(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, stride: int) -> np.ndarray:
    """
    x: (1, C_in, H, W)
    weight: (C_out, C_in, kH, kW)
    """
    _, c_in, h, w = x.shape
    c_out, _, kh, kw = weight.shape
    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    # im2col via numpy sliding_window_view
    windows = np.lib.stride_tricks.sliding_window_view(x[0], (kh, kw), axis=(1, 2))
    # windows shape: (C_in, H-kh+1, W-kw+1, kH, kW)
    windows = windows[:, ::stride, ::stride, :, :]
    # reshape to (out_h * out_w, C_in * kH * kW)
    cols = windows.transpose(1, 2, 0, 3, 4).reshape(out_h * out_w, c_in * kh * kw)
    w_mat = weight.reshape(c_out, c_in * kh * kw).T
    out = cols @ w_mat + bias
    return out.T.reshape(1, c_out, out_h, out_w)


def _batchnorm2d(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> np.ndarray:
    scale = gamma / np.sqrt(var + eps)
    shift = beta - mean * scale
    return x * scale.reshape(1, -1, 1, 1) + shift.reshape(1, -1, 1, 1)


class NumpyDave2CNN:
    """Exact forward pass matching NvidiaEndToEndCNN in eval mode."""

    def __init__(self, npz_path: str):
        self.w = np.load(npz_path)

    def predict(self, x: np.ndarray) -> float:
        # Conv blocks: indices 0, 3, 6, 9, 13 in Sequential (BatchNorm at 1, 4, 7, 10, 14)
        conv_bn_pairs = [(0, 1, 2), (3, 4, 2), (6, 7, 2), (9, 10, 1), (13, 14, 1)]
        cur = x.astype(np.float32)
        for c_idx, bn_idx, stride in conv_bn_pairs:
            cur = _conv2d_valid(
                cur,
                self.w[f"conv_layers.{c_idx}.weight"],
                self.w[f"conv_layers.{c_idx}.bias"],
                stride=stride,
            )
            cur = _batchnorm2d(
                cur,
                self.w[f"conv_layers.{bn_idx}.weight"],
                self.w[f"conv_layers.{bn_idx}.bias"],
                self.w[f"conv_layers.{bn_idx}.running_mean"],
                self.w[f"conv_layers.{bn_idx}.running_var"],
            )
            cur = _elu(cur)

        cur = cur.reshape(1, -1)
        # Linear layers: indices 0, 3, 5, 7 in fc_layers
        for idx, use_elu in [(0, True), (3, True), (5, True), (7, False)]:
            cur = cur @ self.w[f"fc_layers.{idx}.weight"].T + self.w[f"fc_layers.{idx}.bias"]
            if use_elu:
                cur = _elu(cur)
        return float(cur[0, 0])
