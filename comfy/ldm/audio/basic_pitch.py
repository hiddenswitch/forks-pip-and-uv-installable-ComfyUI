"""Native Basic Pitch ICASSP 2022. All frame positions use the original sample clock at export."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ... import model_management, utils
from ...model_patcher import get_model_patcher_class
from ...ops import manual_cast as ops

RATE = 22050
WINDOW = 43844
HOP = 256
TRIM = 15
STRIDE = WINDOW - 2 * TRIM * HOP
FRAMES = 172


class BasicPitch(nn.Module):
    def __init__(self):
        super().__init__()
        for name, shape in [
            ("kernel", (72, 1, 256)),
            ("lowpass", (1, 1, 256)),
            ("scale", (1, 309, 1)),
            ("gain", (1,)),
            ("offset", (1,)),
        ]:
            self.register_buffer(name, torch.empty(shape))
        self.onset = ops.Conv2d(8, 32, 5, stride=(1, 3), padding=(2, 1))
        self.harmonic = ops.Conv2d(8, 8, (3, 39), padding=(1, 19))
        self.contour = ops.Conv2d(8, 1, 5, padding=2)
        self.semitone = ops.Conv2d(1, 32, 7, stride=(1, 3), padding=(3, 2))
        self.note = ops.Conv2d(32, 1, (7, 3), padding=(3, 1))
        self.attack = ops.Conv2d(33, 1, 3, padding=1)

    def spectrogram(self, x):
        bands = []
        for octave in range(9):
            if octave:
                x = F.conv1d(x, self.lowpass, padding=127, stride=2)
            coeff = F.conv1d(F.pad(x, (128, 128), mode="reflect"), self.kernel, stride=HOP >> octave)
            bands.append(coeff.unflatten(1, (2, 36)))
        z = torch.cat(bands[::-1], 2)[:, :, -309:] * self.scale
        power = z.square().sum(1)
        db = 10 * torch.log10(power + 1e-10)
        db = db - db.amin((1, 2), keepdim=True)
        db = db / db.amax((1, 2), keepdim=True).clamp_min(1e-10)
        return (db * self.gain + self.offset).transpose(1, 2)

    def forward(self, wave):
        spec = self.spectrogram(wave[:, None])
        # Subharmonic, fundamental and harmonics two through seven at 36 bins per octave.
        features = torch.stack(
            [F.pad(spec, (-offset, offset))[..., :264] for offset in (-36, 0, 36, 57, 72, 84, 93, 101)], dim=1
        )
        contours = self.contour(self.harmonic(features).relu()).sigmoid()
        notes = self.note(self.semitone(contours).relu()).sigmoid()
        onsets = self.attack(torch.cat((notes, self.onset(features).relu()), 1)).sigmoid()
        return torch.cat((onsets, notes, contours), -1).squeeze(1)


class Transcriber:
    def __init__(self, path):
        state, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        if (metadata or {}).get("basic_pitch") != "icassp_2022":
            raise ValueError("Expected converted Basic Pitch weights")
        with torch.device("meta"):
            model = BasicPitch()
        model.load_state_dict(state, strict=True, assign=True)
        model.eval().requires_grad_(False)
        self.patcher = get_model_patcher_class()(
            model,
            load_device=model_management.get_torch_device(),
            offload_device=model_management.unet_offload_device(),
        )
        model_management.archive_model_dtypes(model)

    @torch.inference_mode()
    def predict(self, mono):
        model_management.load_models_gpu([self.patcher])
        expected = mono.numel() * (FRAMES - 2 * TRIM) // STRIDE
        windows = F.pad(mono, (TRIM * HOP, WINDOW - 1)).unfold(0, WINDOW, STRIDE)
        batches = windows.split(8)
        progress = utils.ProgressBar(len(batches))
        values = []
        for batch in batches:
            model_management.throw_exception_if_processing_interrupted()
            output = self.patcher.model(batch.contiguous().to(self.patcher.load_device))
            values.append(output[:, TRIM:-TRIM].flatten(0, 1).cpu())
            progress.update(1)
        return torch.cat(values)[:expected].split((88, 88, 264), dim=-1)


def frame_sample(frame, rate):
    # Calibration used by the ICASSP model, including its 1.8 ms window correction.
    drift = FRAMES * HOP - WINDOW + RATE * 0.0018
    return round((frame * HOP - (frame // FRAMES) * drift) * rate / RATE)


def decode(outputs, rate, onset_threshold=0.5, frame_threshold=0.3, minimum_ms=127.7):
    onsets, notes, contours = (item.numpy() for item in outputs)
    if len(notes) < 3:
        return []
    minimum = round(minimum_ms * RATE / (1000 * HOP))
    remaining = notes.copy()
    rise = np.zeros_like(notes)
    rise[2:] = np.maximum(0, notes[2:] - np.maximum(notes[1:-1], notes[:-2]))
    if rise.max() > 0:
        rise *= onsets.max() / rise.max()
    scores = np.maximum(onsets, rise)
    mid = scores[1:-1]
    peaks = np.argwhere((mid >= onset_threshold) & (mid > scores[:-2]) & (mid > scores[2:]))
    events = []

    def scan(start, pitch, direction, clear):
        pos = start + direction
        gap = 0
        while 0 < pos < len(notes) - 1 and gap < 11:
            gap = gap + 1 if remaining[pos, pitch] < frame_threshold else 0
            if clear:
                remaining[pos, max(0, pitch - 1) : pitch + 2] = 0
            pos += direction
        return pos - direction * gap

    def record(start, end, pitch):
        if end - start <= minimum:
            return
        center = pitch * 3
        lo, hi = max(0, center - 25), min(264, center + 26)
        bias = np.exp(-0.02 * np.square(np.arange(lo, hi) - center))
        bends = np.argmax(contours[start:end, lo:hi] * bias, axis=1) + lo - center
        events.append(
            dict(
                start=frame_sample(start, rate),
                end=frame_sample(end, rate),
                pitch=pitch + 21,
                velocity=max(1, round(127 * float(notes[start:end, pitch].mean()))),
                bends=[
                    [frame_sample(start + i, rate), round(int(v) * 100 / 3, 4)]
                    for i, v in enumerate(bends)
                    if not i or v != bends[i - 1]
                ],
            )
        )

    for index, key in peaks[::-1]:
        start, pitch = int(index) + 1, int(key)
        end = scan(start, pitch, 1, False)
        if end - start > minimum:
            remaining[start:end, max(0, pitch - 1) : pitch + 2] = 0
            record(start, end, pitch)
    # Visit remaining candidates in stable descending order, skipping energy consumed by earlier notes.
    values = remaining.ravel()
    candidates = np.flatnonzero(values > frame_threshold)
    for index in candidates[np.argsort(-values[candidates], kind="stable")]:
        if not values[index]:
            continue
        values[index] = 0
        pos, pitch = divmod(int(index), 88)
        end = scan(pos, pitch, 1, True) - 1
        start = scan(pos, pitch, -1, True) + 1
        record(start, end, pitch)
    return sorted(events, key=lambda event: (event["start"], event["pitch"]))
