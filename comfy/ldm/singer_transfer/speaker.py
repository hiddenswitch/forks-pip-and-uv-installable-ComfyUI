"""CAMPPlus speaker embedding from mean-centered Kaldi filterbank features."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from ...ops import manual_cast as ops


def fbank(wave):
    x = wave.unfold(-1, 400, 160)
    x = x - x.mean(-1, keepdim=True)
    x = x - 0.97 * torch.cat((x[..., :1], x[..., :-1]), -1)
    window = torch.hann_window(400, periodic=False, device=x.device).pow(0.85)
    power = torch.fft.rfft(x * window, n=512).abs().square()
    low = 1127 * math.log(1 + 20 / 700)
    step = (1127 * math.log(1 + 8000 / 700) - low) / 81
    i = torch.arange(80, device=x.device)[:, None].float()
    left = low + i * step
    middle = low + (i + 1) * step
    right = low + (i + 2) * step
    mel = 1127 * (1 + torch.arange(257, device=x.device) * 31.25 / 700).log()
    bank = torch.minimum((mel - left) / (middle - left), (right - mel) / (right - middle)).clamp_min(0)
    feat = (power @ bank.T).clamp_min(torch.finfo(torch.float32).eps).log()
    return feat - feat.mean(1, keepdim=True)


class Residual(nn.Module):
    def __init__(self, stride):
        super().__init__()
        self.conv1 = ops.Conv2d(32, 32, 3, (stride, 1), 1, bias=False)
        self.bn1 = ops.BatchNorm2d(32)
        self.conv2 = ops.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn2 = ops.BatchNorm2d(32)
        self.shortcut = (
            nn.Sequential(ops.Conv2d(32, 32, 1, (2, 1), bias=False), ops.BatchNorm2d(32))
            if stride == 2
            else nn.Identity()
        )

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(y)) + self.shortcut(x))


class Frontend(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = ops.Conv2d(1, 32, 3, padding=1, bias=False)
        self.bn1 = ops.BatchNorm2d(32)
        self.layer1 = nn.Sequential(Residual(2), Residual(1))
        self.layer2 = nn.Sequential(Residual(2), Residual(1))
        self.conv2 = ops.Conv2d(32, 32, 3, (2, 1), 1, bias=False)
        self.bn2 = ops.BatchNorm2d(32)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x[:, None])))
        return F.relu(self.bn2(self.conv2(self.layer2(self.layer1(x))))).flatten(1, 2)


def activation(width):
    model = nn.Sequential()
    model.add_module("batchnorm", nn.BatchNorm1d(width))
    model.add_module("relu", nn.ReLU())
    return model


class Dense(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.nonlinear1 = activation(channels)
        self.linear1 = ops.Conv1d(channels, 128, 1, bias=False)
        self.nonlinear2 = activation(128)
        self.cam_layer = nn.Module()
        self.cam_layer.linear_local = ops.Conv1d(128, 32, 3, padding=dilation, dilation=dilation, bias=False)
        self.cam_layer.linear1 = ops.Conv1d(128, 64, 1)
        self.cam_layer.linear2 = ops.Conv1d(64, 32, 1)

    def forward(self, x):
        h = self.nonlinear2(self.linear1(self.nonlinear1(x)))
        avg = F.avg_pool1d(h, 100, stride=100, ceil_mode=True)
        pooled = h.mean(-1, keepdim=True) + avg.repeat_interleave(100, dim=-1)[..., : h.shape[-1]]
        layer = self.cam_layer
        weights = layer.linear2(F.relu(layer.linear1(pooled))).sigmoid()
        return torch.cat((x, layer.linear_local(h) * weights), 1)


class Speaker(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = Frontend()
        net = nn.Sequential()
        net.tdnn = nn.Sequential()
        net.tdnn.linear = ops.Conv1d(320, 128, 5, 2, 2, bias=False)
        net.tdnn.nonlinear = activation(128)
        channels = 128
        for i, depth in enumerate((12, 24, 16), 1):
            block = nn.Sequential()
            for j in range(depth):
                block.add_module(f"tdnnd{j + 1}", Dense(channels, 1 if i == 1 else 2))
                channels += 32
            net.add_module(f"block{i}", block)
            transit = nn.Sequential()
            transit.nonlinear = activation(channels)
            transit.linear = ops.Conv1d(channels, channels // 2, 1, bias=False)
            net.add_module(f"transit{i}", transit)
            channels //= 2
        net.out_nonlinear = activation(channels)
        self.xvector = net
        self.dense = nn.Sequential()
        self.dense.linear = ops.Conv1d(channels * 2, 192, 1, bias=False)
        self.dense.nonlinear = nn.Sequential()
        self.dense.nonlinear.batchnorm = nn.BatchNorm1d(192, affine=False)

    def forward(self, x):
        h = self.xvector(self.head(x.transpose(1, 2)))
        stats = torch.cat((h.mean(-1), h.std(-1)), 1)
        return self.dense(stats[:, :, None]).squeeze(-1)
