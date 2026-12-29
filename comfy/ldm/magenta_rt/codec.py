# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from magenta-community/magenta-realtime-3 (1261f15) for
# ComfyUI model management, per-job sampling and offline aligned renders.

"""PyTorch port of the SpectroStream decoder (codes -> embeddings -> waveform).

Feature maps are carried as torch NCHW tensors [b, C, T(time), F(freq)] so
F.conv2d applies directly. JAX conv kernels are stored [kh, kw, cin, cout]
(HWIO) and permuted to OIHW. Padding replicates sequence_layers semicausal
(time) / symmetric (freq) for Conv2D, and causal(time)/same(freq) transpose
conv via input dilation + explicit pad + valid conv.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Architecture constants for the 40ms 48kHz stereo config.
RATIOS = ((1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1))
CHANNEL_SPLITS = 2
INPUT_BINS = 5
INPUT_CHANNELS = 512
FRAME_LENGTH = 960
FRAME_STEP = 480
FFT_LENGTH = 960
NUM_BINS = 480
TOTAL_TIME_STRIDE = 4
DECODER_LOOKAHEAD = 1


def _semicausal_pad(k, s, d=1):
    eff = (k - 1) * d + 1
    left = max(eff - s, 0)
    return left, (eff - 1) - left


def _sym_freq_pad(kw, sw, dw=1):
    pad = max((kw - 1) * dw + 1 - sw, 0)
    return pad // 2, pad - pad // 2


def _transpose_pad(k, s, mode):
    eff = k
    if mode == "causal":
        amt = eff + s - 2
        left = eff - 1
        return left, amt - left
    elif mode == "same":
        amt = eff + s - 2
        if s > eff - 1:
            left = eff - 1
        else:
            left = int(np.ceil(amt / 2))
        return left, amt - left
    raise ValueError(mode)


def _hann_window(n):
    # periodic raised cosine, a=b=0.5 (matches signal.hann_window)
    even = 1 - n % 2
    denom = n + even - 1  # periodic -> n
    count = np.arange(n)
    return (0.5 - 0.5 * np.cos(2 * np.pi * count / denom)).astype(np.float32)


def _inverse_stft_window(frame_length, frame_step):
    fwd = _hann_window(frame_length)
    denom = fwd**2
    overlaps = -(-frame_length // frame_step)
    denom = np.pad(denom, (0, overlaps * frame_step - frame_length))
    denom = denom.reshape(overlaps, frame_step).sum(0, keepdims=True)
    denom = np.tile(denom, (overlaps, 1)).reshape(overlaps * frame_step)[:frame_length]
    return np.where(denom == 0.0, 0.0, fwd / denom).astype(np.float32)


def _dilate2d(x, strides):
    sh, sw = strides
    b, c, h, w = x.shape
    if sh > 1:
        y = x.new_zeros(b, c, (h - 1) * sh + 1, w)
        y[:, :, ::sh, :] = x
        x = y
        b, c, h, w = x.shape
    if sw > 1:
        y = x.new_zeros(b, c, h, (w - 1) * sw + 1)
        y[:, :, :, ::sw] = x
        x = y
    return x


def elu(x):
    return F.elu(x, alpha=1.0)


class SpectroStream(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.w = nn.ParameterDict(
            {k: nn.Parameter(torch.empty_like(v, device="meta"), requires_grad=False) for k, v in weights.items()}
        )

    def _g(self, name):
        return self.w[name.replace("/", "__")]

    # ---- conv primitives ----
    def _conv1x1(self, x, prefix):
        w = self._g(prefix + "/conv/kernel")  # [1,1,cin,cout]
        b = self._g(prefix + "/conv/bias")
        wk = w.permute(3, 2, 0, 1).to(x.dtype)
        return F.conv2d(x, wk, bias=b.to(x.dtype))


class SpectroStreamDecoder(SpectroStream):
    def __init__(self, weights):
        super().__init__(weights)
        self.register_buffer(
            "inv_window", torch.from_numpy(_inverse_stft_window(FRAME_LENGTH, FRAME_STEP)), persistent=False
        )

    def _upsample(self, x, strides):
        if strides[0] > 1:
            x = x.repeat_interleave(strides[0], dim=2)
        if strides[1] > 1:
            x = x.repeat_interleave(strides[1], dim=3)
        return x

    def _s_conv2d(self, x, prefix, kh, kw, st, key, strides=(1, 1), dil=(1, 1)):
        pt = _semicausal_pad(kh, strides[0], dil[0])
        pf = _sym_freq_pad(kw, strides[1], dil[1])
        c = st.get(key)
        if c is None:
            c = x.new_zeros(x.shape[0], x.shape[1], pt[0], x.shape[3])
        xc = torch.cat([c, x], dim=2)
        st[key] = xc[:, :, xc.shape[2] - pt[0] :, :] if pt[0] > 0 else c
        xp = F.pad(xc, (pf[0], pf[1], 0, pt[1]))
        w = self._g(prefix + "/conv/kernel")
        b = self._g(prefix + "/conv/bias")
        return F.conv2d(xp, w.permute(3, 2, 0, 1).to(x.dtype), bias=b.to(x.dtype), stride=strides, dilation=dil)

    def _s_conv_transpose(self, x, prefix, kh, kw, strides, st, key):
        sh, sw = strides
        pt = _transpose_pad(kh, sh, "causal")
        pf = _transpose_pad(kw, sw, "same")
        ctx = (pt[0] + sh - 1) // sh + 1
        c = st.get(key)
        if c is None:
            c = x.new_zeros(x.shape[0], x.shape[1], ctx, x.shape[3])
        C = x.shape[2]
        xc = torch.cat([c, x], dim=2)
        st[key] = xc[:, :, xc.shape[2] - ctx :, :]
        xp = F.pad(_dilate2d(xc, strides), (pf[0], pf[1], pt[0], pt[1]))
        w = self._g(prefix + "/conv/kernel")
        b = self._g(prefix + "/conv/bias")
        out = F.conv2d(xp, w.permute(3, 2, 0, 1).to(x.dtype), bias=b.to(x.dtype), stride=1)
        return out[:, :, out.shape[2] - C * sh :, :]

    def _s_resunit(self, x, prefix, strides, transposed, kt, st, key):
        inp = x
        y = elu(x)
        if transposed:
            kh, kw = kt
            y = self._s_conv_transpose(
                y, prefix + "/conv2dtranspose_%dx%d" % (kh, kw), kh, kw, strides, st, key + "/ct"
            )
        else:
            y = self._s_conv2d(y, prefix + "/conv2d_3x3_a", 3, 3, st, key + "/a")
        y = elu(y)
        y = self._s_conv2d(y, prefix + "/conv2d_3x3", 3, 3, st, key + "/b")
        sc = inp
        if (prefix + "/shortcut_layer/conv1x1/conv/kernel").replace("/", "__") in self.w:
            sc = self._conv1x1(sc, prefix + "/shortcut_layer/conv1x1")
        if strides != (1, 1):
            sc = self._upsample(sc, strides)
        return y + sc

    def _s_decode_emb(self, emb_new, st):
        b, t, _ = emb_new.shape
        x = emb_new.permute(0, 2, 1).unsqueeze(-1)
        main = self._conv1x1(x, "input_layer/conv1x1_first")
        sc = self._conv1x1(x, "input_layer/shortcut_layer/conv1x1_b1")
        sc = elu(sc)
        sc = self._conv1x1(sc, "input_layer/shortcut_layer/conv1x1_b2")
        x = (main + sc).squeeze(-1).view(b, INPUT_BINS, INPUT_CHANNELS, t).permute(0, 2, 3, 1)
        x = self._s_resunit(x, "input_layers_residual_unit", (1, 1), False, None, st, "ilru")
        rev = RATIOS[::-1]
        x = self._s_resunit(x, "decoder_0", rev[0], True, (max(3, 2 * rev[0][0]), max(3, 2 * rev[0][1])), st, "d0")
        outs = []
        for gi, g in enumerate(torch.chunk(x, CHANNEL_SPLITS, dim=1)):
            h = g
            for i in range(1, len(RATIOS)):
                s = rev[i]
                h = self._s_resunit(h, f"decoder_{i}", s, True, (max(3, 2 * s[0]), max(3, 2 * s[1])), st, f"g{gi}/d{i}")
            h = elu(h)
            h = self._s_conv2d(h, "output_layer/base_conv_last", 7, 7, st, f"g{gi}/out")
            outs.append(h)
        return torch.cat(outs, dim=1)

    def _s_istft(self, xnew, st):
        v = xnew.permute(0, 2, 3, 1).contiguous()
        b, T, nb, nc = v.shape
        if T == 0:
            return xnew.new_zeros(b, 0, 2)
        v = F.pad(v, (0, 0, 0, 1)).float()
        comp = torch.view_as_complex(v.view(b, T, 481, nc // 2, 2).contiguous())
        frames = torch.fft.irfft(comp, n=FFT_LENGTH, dim=2) * self.inv_window.view(1, 1, FRAME_LENGTH, 1)
        fr = frames.permute(0, 3, 1, 2)
        tail = st.get("_tail")
        if tail is None:
            tail = fr.new_zeros(b, 2, FRAME_STEP)
        emits = []
        for i in range(T):
            f = fr[:, :, i, :]
            emits.append(tail + f[:, :, :FRAME_STEP])
            tail = f[:, :, FRAME_STEP:]
        st["_tail"] = tail
        return torch.cat(emits, dim=2).permute(0, 2, 1)

    def decode_streaming(self, emb_new, state):
        """Incremental decode. `state` is a mutable dict (start with {}). Returns the
        newly-available audio [b, N, 2] for `emb_new` [b, t_new, 256], carrying overlap
        + per-layer conv state across calls. One frame of decoder latency."""
        x = self._s_decode_emb(emb_new, state)
        wm = state.get("_warm", DECODER_LOOKAHEAD * TOTAL_TIME_STRIDE)
        if wm > 0:
            d = min(wm, x.shape[2])
            x = x[:, :, d:, :]
            state["_warm"] = wm - d
        return self._s_istft(x, state)


def codes_to_embeddings(codes, quantizer_embedding):
    """codes: [b,t,Q] long (0..1023); quantizer_embedding: [64,1024,256]. Sum over levels."""
    Q = codes.shape[-1]
    out = None
    for i in range(Q):
        e = quantizer_embedding[i][codes[..., i]]  # [b,t,256]
        out = e if out is None else out + e
    return out


NUM_INPUT_BINS = 480
NUM_FEATURES = 256
# encoder block strides = forward ratios (decoder reverses them); recombo at block 6.


def stft_forward(wav, frame_length=FRAME_LENGTH, frame_step=FRAME_STEP, fft_length=FFT_LENGTH):
    """wav [b,S,2] -> spectrogram NCHW [b,4,T,480] (reverse-causal STFT, keep_dc)."""
    b, S, C = wav.shape
    wavp = F.pad(wav, (0, 0, 0, frame_length - 1))  # reverse_causal: pad time right
    nf = (wavp.shape[1] - frame_length) // frame_step + 1
    idx = (
        torch.arange(frame_length, device=wav.device)[None, :]
        + torch.arange(nf, device=wav.device)[:, None] * frame_step
    )
    frames = wavp[:, idx, :]  # [b,nf,frame_length,2]
    win = torch.from_numpy(_hann_window(frame_length)).to(wav.device, wav.dtype)
    frames = frames * win[None, None, :, None]
    spec = torch.fft.rfft(frames.float(), n=fft_length, dim=2)  # [b,nf,481,2] complex
    sf = torch.view_as_real(spec).reshape(b, nf, fft_length // 2 + 1, C * 2)  # bitcast
    sf = sf[:, :, :-1, :]  # keep_dc: drop Nyquist -> [b,nf,480,4]
    return sf.permute(0, 3, 1, 2).contiguous()  # [b,4,T,480]


class SpectroStreamEncoder(SpectroStream):
    def __init__(self, weights):
        super().__init__(weights)
        self.register_buffer("quantizer", torch.empty(64, 1024, 256, device="meta"))

    def _conv(self, x, prefix, kh, kw, strides=(1, 1)):
        w = self._g(prefix + "/conv/kernel")
        bdat = self._g(prefix + "/conv/bias")
        pt = _semicausal_pad(kh, strides[0])
        pf = _sym_freq_pad(kw, strides[1])
        x = F.pad(x, (pf[0], pf[1], pt[0], pt[1]))
        return F.conv2d(x, w.permute(3, 2, 0, 1).to(x.dtype), bias=bdat.to(x.dtype), stride=strides)

    def _avgpool(self, x, strides):
        # semicausal time pad, valid freq; pool_size=strides
        pt = _semicausal_pad(strides[0], strides[0])
        x = F.pad(x, (0, 0, pt[0], pt[1]))
        return F.avg_pool2d(x, kernel_size=strides, stride=strides)

    def _block(self, x, prefix, strides, kt):
        """non-transposed residual unit: act->conv3x3(in)->act->convKxK_a(out,strided) + shortcut."""
        inp = x
        y = elu(x)
        y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
        y = elu(y)
        kh, kw = kt
        y = self._conv(y, prefix + "/conv2d_%dx%d_a" % (kh, kw), kh, kw, strides)
        sc = inp
        has_sc = (prefix + "/shortcut_layer/conv1x1/conv/kernel").replace("/", "__") in self.w
        if strides != (1, 1):
            sc = self._avgpool(sc, strides)
        if has_sc:
            w = self._g(prefix + "/shortcut_layer/conv1x1/conv/kernel")
            bdat = self._g(prefix + "/shortcut_layer/conv1x1/conv/bias")
            sc = F.conv2d(sc, w.permute(3, 2, 0, 1).to(sc.dtype), bias=bdat.to(sc.dtype))
        return y + sc

    def _bottleneck(self, x, prefix):
        # non-transposed stride-1 unit: conv2d_3x3 first, then conv2d_3x3_a.
        inp = x
        y = elu(x)
        y = self._conv(y, prefix + "/conv2d_3x3", 3, 3)
        y = elu(y)
        y = self._conv(y, prefix + "/conv2d_3x3_a", 3, 3)
        return y + inp

    def _group_stack(self, x):
        """base_conv + encoder_0..5 for one channel-split group."""
        x = self._conv(x, "base_conv_first", 7, 7)
        fwd = RATIOS  # forward order for encoder
        for i in range(6):  # blocks 0..5 are inside the groups (recombo at 6)
            s = fwd[i]
            kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
            x = self._block(x, f"encoder_{i}", s, kt)
        return x

    def forward_features(self, wav):
        """wav [b,S,2] -> embeddings [b,T,256]."""
        x = stft_forward(wav)  # [b,4,T,480]
        groups = torch.chunk(x, CHANNEL_SPLITS, dim=1)  # 2 x [b,2,T,480]
        outs = [self._group_stack(g) for g in groups]
        x = torch.cat(outs, dim=1)  # concat -> [b,512,T,5]
        s = RATIOS[6]
        kt = (max(3, 2 * s[0]), max(3, 2 * s[1]))
        x = self._block(x, "encoder_6", s, kt)  # [b,256,T,5]
        x = self._bottleneck(x, "bottleneck")
        # Flatten freq into channels: [b,256,T,5] -> [b,T,1280]
        b, c, t, fbin = x.shape
        flat = x.permute(0, 2, 3, 1).reshape(b, t, fbin * c)  # jax flatten order (freq,channel)
        # output_convs residual on [b,T,1,1280] (NCHW with C=1280,F=1)
        h = flat.permute(0, 2, 1).unsqueeze(-1)  # [b,1280,T,1]
        main = self._conv1x1(h, "output_convs/conv1x1_last")
        sc = self._conv1x1(elu(h), "output_convs/shortcut_layer/conv1x1_b1")
        sc = self._conv1x1(elu(sc), "output_convs/shortcut_layer/conv1x1_b2")
        out = main + sc  # [b,256,T,1]
        return out.squeeze(-1).permute(0, 2, 1)  # [b,T,256]


def rvq_encode(embeddings, quantizer_embedding, num_levels=12):
    """embeddings [b,T,256] -> codes [b,T,num_levels] via residual nearest-neighbor."""
    residual = embeddings
    codes = []
    for i in range(num_levels):
        cb = quantizer_embedding[i]  # [1024,256]
        # squared L2 distance argmin
        d = (
            residual.pow(2).sum(-1, keepdim=True) - 2 * residual @ cb.t() + cb.pow(2).sum(-1)[None, None, :]
        )  # [b,T,1024]
        idx = d.argmin(-1)  # [b,T]
        codes.append(idx)
        residual = residual - cb[idx]
    return torch.stack(codes, dim=-1)
