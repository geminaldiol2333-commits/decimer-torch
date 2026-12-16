"""Pure PyTorch implementation of EfficientNetV2-M backbone matching DECIMER 2.7.1."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockSpec:
    num_repeat: int
    kernel_size: int
    strides: int
    expand_ratio: int
    input_filters: int
    output_filters: int
    fused: bool
    se_ratio: Optional[float]


V2_M_STAGE_SPECS: Tuple[BlockSpec, ...] = (
    BlockSpec(3, 3, 1, 1, 24, 24, True, None),
    BlockSpec(5, 3, 2, 4, 24, 48, True, None),
    BlockSpec(5, 3, 2, 4, 48, 80, True, None),
    BlockSpec(7, 3, 2, 4, 80, 160, False, 0.25),
    BlockSpec(14, 3, 1, 6, 160, 176, False, 0.25),
    BlockSpec(18, 3, 2, 6, 176, 304, False, 0.25),
    BlockSpec(5, 3, 1, 6, 304, 512, False, 0.25),
)


def _same_pad_2d(x: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """Apply TensorFlow-exact asymmetric SAME padding on NCHW tensor."""
    if stride == 1 and kernel_size == 1:
        return x
    h, w = x.shape[-2], x.shape[-1]
    out_h = math.ceil(h / stride)
    out_w = math.ceil(w / stride)
    pad_h = max((out_h - 1) * stride + kernel_size - h, 0)
    pad_w = max((out_w - 1) * stride + kernel_size - w, 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    if pad_top == 0 and pad_bottom == 0 and pad_left == 0 and pad_right == 0:
        return x
    return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom))


class Conv2dSame(nn.Conv2d):
    """Conv2d with TensorFlow SAME padding semantics."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride[0] == 1 and self.kernel_size[0] == 3:
            # Fast symmetric pad for stride=1, k=3
            return F.conv2d(
                x,
                self.weight,
                self.bias,
                self.stride,
                padding=1,
                dilation=self.dilation,
                groups=self.groups,
            )
        x = _same_pad_2d(x, self.kernel_size[0], self.stride[0])
        return F.conv2d(
            x,
            self.weight,
            self.bias,
            self.stride,
            padding=0,
            dilation=self.dilation,
            groups=self.groups,
        )


class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation with SiLU and Conv1x1 biases (matching TF effnetv2)."""

    def __init__(self, expanded_channels: int, reduced_channels: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(expanded_channels, reduced_channels, kernel_size=1, bias=True)
        self.expand = nn.Conv2d(reduced_channels, expanded_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        se = x.mean(dim=(2, 3), keepdim=True)
        se = F.silu(self.reduce(se))
        se = torch.sigmoid(self.expand(se))
        return x * se


class FusedMBConvBlock(nn.Module):
    """Fused MBConv block (stages 0-2)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
    ) -> None:
        super().__init__()
        self.has_expand = expand_ratio != 1
        self.has_residual = stride == 1 and in_channels == out_channels

        if self.has_expand:
            mid_channels = in_channels * expand_ratio
            self.expand_conv = Conv2dSame(in_channels, mid_channels, kernel_size, stride=stride, bias=False)
            self.expand_bn = nn.BatchNorm2d(mid_channels, eps=1e-3, momentum=0.1)
            self.project_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.project_bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)
        else:
            self.project_conv = Conv2dSame(in_channels, out_channels, kernel_size, stride=stride, bias=False)
            self.project_bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        if self.has_expand:
            out = F.silu(self.expand_bn(self.expand_conv(out)))
            out = self.project_bn(self.project_conv(out))
        else:
            out = F.silu(self.project_bn(self.project_conv(out)))
        if self.has_residual:
            out = out + x
        return out


class MBConvBlock(nn.Module):
    """Inverted residual MBConv + SE block (stages 3-6)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        expand_ratio: int,
        se_ratio: Optional[float],
    ) -> None:
        super().__init__()
        self.has_expand = expand_ratio != 1
        self.has_residual = stride == 1 and in_channels == out_channels
        mid_channels = in_channels * expand_ratio

        if self.has_expand:
            self.expand_conv = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, bias=False)
            self.expand_bn = nn.BatchNorm2d(mid_channels, eps=1e-3, momentum=0.1)

        self.dw_conv = Conv2dSame(
            mid_channels,
            mid_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=mid_channels,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(mid_channels, eps=1e-3, momentum=0.1)

        if se_ratio is not None and 0.0 < se_ratio <= 1.0:
            reduced = max(1, int(in_channels * se_ratio))
            self.se: Optional[SqueezeExcite] = SqueezeExcite(mid_channels, reduced)
        else:
            self.se = None

        self.project_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.project_bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        if self.has_expand:
            out = F.silu(self.expand_bn(self.expand_conv(out)))
        out = F.silu(self.dw_bn(self.dw_conv(out)))
        if self.se is not None:
            out = self.se(out)
        out = self.project_bn(self.project_conv(out))
        if self.has_residual:
            out = out + x
        return out


class Stem(nn.Module):
    """EfficientNetV2 stem: 3x3 stride-2 conv + BN(eps=1e-3) + SiLU."""

    def __init__(self, out_channels: int = 24) -> None:
        super().__init__()
        self.conv = Conv2dSame(3, out_channels, kernel_size=3, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.bn(self.conv(x)))


class EfficientNetV2MEncoder(nn.Module):
    """Headless EfficientNetV2-M encoder producing (B, 256, 512) image embeddings."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = Stem(V2_M_STAGE_SPECS[0].input_filters)
        blocks: List[nn.Module] = []
        for spec in V2_M_STAGE_SPECS:
            in_ch = spec.input_filters
            out_ch = spec.output_filters
            for r in range(spec.num_repeat):
                stride = spec.strides if r == 0 else 1
                if spec.fused:
                    blocks.append(
                        FusedMBConvBlock(
                            in_channels=in_ch,
                            out_channels=out_ch,
                            kernel_size=spec.kernel_size,
                            stride=stride,
                            expand_ratio=spec.expand_ratio,
                        )
                    )
                else:
                    blocks.append(
                        MBConvBlock(
                            in_channels=in_ch,
                            out_channels=out_ch,
                            kernel_size=spec.kernel_size,
                            stride=stride,
                            expand_ratio=spec.expand_ratio,
                            se_ratio=spec.se_ratio,
                        )
                    )
                in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)

    def forward_features(
        self, x: torch.Tensor, capture_blocks: Optional[Tuple[int, ...]] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        stages: Dict[str, torch.Tensor] = {}
        x = self.stem(x)
        if capture_blocks is not None:
            stages["stem"] = x
        capture_set = set(capture_blocks) if capture_blocks is not None else set()
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in capture_set:
                stages[f"block_{idx}"] = x
        return x, stages

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat, _ = self.forward_features(x)
        # Match TF NHWC Reshape((256, 512)): NCHW -> NHWC -> flatten spatial dims
        b, c, h, w = feat.shape
        return feat.permute(0, 2, 3, 1).reshape(b, h * w, c)
