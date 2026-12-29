"""Singing note extraction with a learned word boundary guide."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from ... import audio, model_management as mm, utils
from ..audio import rmvpe
from ..audio.managed import managed
from .model import Predictor

RATE = 24000
HOP = 128


def boundaries(logits, threshold, length, words=None):
    scores = logits[0].sigmoid().cpu()
    active = scores > threshold
    changes = F.pad(active.to(torch.int8), (1, 0)).diff()
    starts = (changes == 1).nonzero().flatten().tolist()
    stops = (changes == -1).nonzero().flatten().tolist()
    result = torch.zeros_like(scores, dtype=torch.long)
    previous = -1
    for start, stop in zip(starts, stops):
        peak = start + int(scores[start:stop].argmax())
        if previous > 0 and peak - previous < 17:
            result[previous] = 0
            peak = round((previous + peak) / 2)
        result[peak] = 1
        previous = peak
    if words is not None:
        guide = words[0].cpu()
        for pos in guide.nonzero().flatten().tolist():
            region = slice(max(0, pos - 8), pos + 8)
            nearby = int(result[region].sum())
            if nearby == 1 and not result[pos]:
                result[region] = guide[region]
            elif nearby > 1:
                candidates = [
                    k
                    for delta in range(1, 9)
                    for k in (pos - delta, pos + delta)
                    if 0 <= k < len(result) and result[k] and not guide[k]
                ]
                if candidates:
                    result[candidates[0]] = 0
            result[pos] = 1
    result[0] = 0
    result[length - 1 :] = 0
    return result[None].to(logits.device)


def coarse_pitch(hz, length, frames):
    hz = hz.numpy().copy()
    hz[hz < 30] = 0
    for index in range(len(hz) - 7):
        if not hz[index] and not hz[index + 7]:
            hz[index : index + 8] = 0
    timeline = np.arange(len(hz)) * 0.01
    positions = np.arange(0, timeline[-1], HOP / RATE)[:length]
    f0 = torch.from_numpy(np.interp(positions, timeline, hz)).float()
    uv = torch.from_numpy(np.interp(positions, timeline, hz == 0) > 0.5)
    f0[uv] = 0
    f0 = F.pad(f0, (0, frames - len(f0)))
    uv = F.pad(f0[:length] == 0, (0, frames - length))
    lo, hi = math.log1p(50 / 700), math.log1p(900 / 700)
    bins = ((torch.log1p(f0 / 700) - lo) * 254 / (hi - lo) + 1.5).long().clamp(1, 255)
    return bins[None], uv[None].long()


class Transcriber:
    def __init__(self, path):
        data, meta = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (meta or {}).get("rosvot") != "m4singer":
            raise ValueError("Expected a converted ROSVOT checkpoint")
        with torch.device("meta"):
            networks = {"rmvpe": rmvpe.Network(), "rwbd": Predictor(True), "rosvot": Predictor(False)}
        self.models = {
            name: managed(module, {k.removeprefix(name + "."): v for k, v in data.items() if k.startswith(name + ".")})
            for name, module in networks.items()
        }
        self.filters = data["mel_filters"]

    def load(self, name):
        mm.throw_exception_if_processing_interrupted()
        patcher = self.models[name]
        mm.load_models_gpu([patcher])
        return patcher.model, patcher.load_device

    def features(self, wave):
        length = math.ceil(wave.size(-1) / HOP)
        frames = math.ceil(length / 16) * 16
        wave = F.pad(wave, (0, frames * HOP - wave.size(-1)))
        model, device = self.load("rmvpe")
        x = audio.resample(wave.to(device), RATE, 16000, lowpass_filter_width=128)
        spec = torch.stft(
            x, 1024, 160, window=torch.hann_window(1024).to(device), pad_mode="constant", return_complex=True
        )
        scores = model((model.filters @ spec.abs()).clamp_min(1e-5).log())[0]
        hz, _ = rmvpe.decode(scores.cpu(), 0.03)
        pitch, uv = coarse_pitch(hz, length, frames)
        padded = F.pad(wave.to(device).clamp(-1, 1), (192, 192), mode="reflect")
        spec = torch.stft(padded, 512, HOP, window=torch.hann_window(512).to(device), center=False, return_complex=True)
        mel = (
            (self.filters.to(device) @ (torch.view_as_real(spec).square().sum(-1) + 1e-9).sqrt())
            .clamp_min(1e-5)
            .log10()
            .transpose(1, 2)[..., :40]
            .cpu()
        )
        mel[:, length:] = 0
        return length, mel, pitch, uv

    def window(self, wave, threshold):
        length, mel, pitch, uv = self.features(wave)
        word_model, device = self.load("rwbd")
        logits, _ = word_model(mel.to(device), pitch.to(device), uv.to(device))
        words = boundaries(logits, 0.9, length)
        model, device = self.load("rosvot")
        logits, x = model(mel.to(device), pitch.to(device), uv.to(device), words.to(device))
        notes = boundaries(logits, threshold, length, words)
        pitches = model.pitch_decoder(x, notes)
        return words[0].cpu(), notes[0].cpu(), pitches[0].cpu()

    @torch.inference_mode()
    def transcribe(self, waveform, rate, bpm, threshold):
        if waveform.ndim != 3 or waveform.size(0) != 1 or not waveform.numel() or rate <= 0:
            raise ValueError("Expected one nonempty vocal take")
        samples = waveform.size(-1)
        mono = audio.resample(waveform.cpu().float().mean(1), rate, RATE)
        frames = math.ceil(mono.size(-1) / HOP)
        notes = []
        words = []
        stride = 4000 if frames <= 4000 else 3200
        progress = utils.ProgressBar(math.ceil(frames / stride))
        for start in range(0, frames, stride):
            mm.throw_exception_if_processing_interrupted()
            left = max(0, start - 400)
            stop = min(start + stride, frames)
            window = mono[:, left * HOP : (stop + 400) * HOP]
            if window.abs().max() > 0:
                guide, bd, pitches = self.window(window, threshold)
                words.extend(left + i for i in guide.nonzero().flatten().tolist() if start <= left + i < stop)
                append_notes(notes, start, stop, left, bd, pitches)
            progress.update(1)

        def position(frame):
            return min(samples, round(frame * HOP * rate / RATE))

        events = []
        for begin, end, pitch in notes:
            if pitch and position(begin) < position(end):
                events.append(dict(start=position(begin), end=position(end), pitch=pitch, velocity=100))
        score = dict(sample_rate=rate, samples=samples, program=0, bpm=bpm, notes=events)
        return score, [position(frame) for frame in words]


def append_notes(notes, start, stop, left, bd, pitches):
    bounds = [left, *[left + i for i in bd.nonzero().flatten().tolist()], stop]
    for a, b, pitch in zip(bounds, bounds[1:], pitches.tolist()):
        begin, end = max(a, start), min(b, stop)
        if begin >= end:
            continue
        if a < start and notes and notes[-1][1:] == (start, pitch):
            notes[-1] = (notes[-1][0], end, pitch)
        else:
            notes.append((begin, end, pitch))
