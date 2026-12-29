"""Frame alignment and phonetic score conditioning for SoulX-Singer."""

import torch
from torch import nn
from torch.nn import functional as F

from ...ops import manual_cast as ops
from .model import Singer, pitch_bins


class ResponseNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x):
        norms = x.norm(dim=1, keepdim=True)
        return self.gamma * (x * (norms / (norms.mean(-1, keepdim=True) + 1e-6))) + self.beta + x


class PhonemeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.dwconv = ops.Conv1d(512, 512, 7, padding=3, groups=512)
        self.norm = ops.LayerNorm(512, eps=1e-6)
        self.pwconv1 = ops.Linear(512, 1024)
        self.pwconv2 = ops.Linear(1024, 512)
        self.grn = ResponseNorm(1024)

    def forward(self, x):
        hidden = self.norm(self.dwconv(x.transpose(1, 2)).transpose(1, 2))
        return x + self.pwconv2(self.grn(F.gelu(self.pwconv1(hidden))))


class ScoreSinger(Singer):
    def __init__(self):
        super().__init__()
        self.note_text_encoder = ops.Embedding(3000, 512)
        self.note_pitch_encoder = ops.Embedding(256, 512)
        self.note_type_encoder = ops.Embedding(256, 512)
        self.preflow = nn.Sequential(*(PhonemeBlock() for _ in range(4)))

    def encode(self, prompt, target, control, device):
        def pair(key):
            return torch.cat((prompt[key], target[key]), 1).to(device)

        tokens = pair("phoneme")
        types = pair("note_type")
        frame_ids = torch.cat((prompt["mel2note"], target["mel2note"] + prompt["phoneme"].shape[1]), 1).to(device)
        if control == "score":
            notes = pair("note_pitch")
            f0 = torch.zeros_like(frame_ids)
        else:
            notes = torch.zeros_like(types)
            f0 = pitch_bins(pair("f0"))
        features = self.note_pitch_encoder(notes) + self.note_type_encoder(types) + self.note_text_encoder(tokens)
        return self.preflow(features)[:, frame_ids[0]] + self.f0_encoder(f0)


def align(meta, phones):
    fields = [meta[k].split() for k in ("duration", "phoneme", "note_pitch", "note_type")]
    events = []
    elapsed = 0.0
    lengths = []
    for seconds, phone, pitch, kind in zip(*fields, strict=True):
        seconds = float(seconds)
        pitch = int(pitch)
        kind = int(kind)
        if not 0.0 < seconds <= 60 or not 0 <= pitch <= 127 or not 0 <= kind <= 255:
            raise ValueError("Invalid duration, MIDI pitch or note type")
        if phone in ("<AP>", "<SP>"):
            phone = "<SP>"
            kind = 1
            if events and events[-1][1:3] == (phone, pitch):
                lengths[-1] += seconds
                elapsed += seconds
                continue
        lengths.append(seconds)
        events.append((round(elapsed * 24000 / 480), phone, pitch, kind))
        elapsed += seconds
    if not 0.1 <= elapsed <= 60:
        raise ValueError("Supply a score of 0.1 to 60 seconds")
    frames = int(sum(lengths) * 24000 / 480)
    mapping = torch.zeros(frames, dtype=torch.long)
    ids = [0]
    pitches = [0]
    types = [1]
    for i, (start, phone, pitch, kind) in enumerate(events):
        end = events[i + 1][0] if i + 1 < len(events) else frames
        syllable = ["en_" + p for p in phone[3:].split("-")] + ["<SEP>"] if phone.startswith("en_") else [phone]
        if end <= start or start >= frames:
            raise ValueError("Notes must span at least one 20 ms frame")
        offset = len(ids)
        for symbol in ["<BOW>", *syllable, "<EOW>"]:
            if symbol not in phones:
                raise ValueError(f"Unknown SoulX phoneme {symbol}")
            ids.append(phones[symbol])
            pitches.append(pitch)
            types.append(kind)
        mapping[start] = offset
        width = len(syllable)
        repetitions = max(0, (end - start - 2) // width)
        if repetitions:
            mapping[start + 1 : start + 1 + width * repetitions] = torch.arange(offset + 1, offset + 1 + width).repeat(
                repetitions
            )
        mapping[end - 1] = offset + width + 1
    result = {
        "phoneme": torch.tensor([ids]),
        "note_pitch": torch.tensor([pitches]),
        "note_type": torch.tensor([types]),
        "mel2note": mapping[None],
    }
    if meta.get("f0"):
        hz = torch.tensor([float(v) for v in meta["f0"].split()][:frames])
        if not torch.isfinite(hz).all() or hz.min() < 0:
            raise ValueError("Expected finite nonnegative pitch in Hz")
        result["f0"] = hz[None]
        result["mel2note"] = mapping[None, : len(hz)]
    return result


def from_midi(midi, lyrics):
    notes = sorted(midi["notes"], key=lambda n: n["start"])
    phones = lyrics.split()
    if len(notes) != len(phones) or not notes:
        raise ValueError("Supply exactly one phonetic syllable per note, using _ to sustain")
    events = []
    pos = 0

    def tick(sample):
        return round(50 * sample / midi["sample_rate"])

    for note, phone in zip(notes, phones):
        start = tick(note["start"])
        end = tick(note["end"])
        if start < pos or end <= start or note.get("program", midi["program"]) == 128:
            raise ValueError("Use a monophonic melody with notes at least 20 ms long")
        if start > pos:
            events.append((start - pos, "<SP>", 0, 1))
        sustain = phone == "_"
        if sustain:
            if not events or events[-1][1] == "<SP>":
                raise ValueError("Only sustain a preceding sung note")
            phone = events[-1][1]
        events.append((end - start, phone, note["pitch"], 3 if sustain else 2))
        pos = end
    if tick(midi["samples"]) > pos:
        events.append((tick(midi["samples"]) - pos, "<SP>", 0, 1))
    return {
        "duration": " ".join(str(e[0] / 50) for e in events),
        "phoneme": " ".join(e[1] for e in events),
        "note_pitch": " ".join(str(e[2]) for e in events),
        "note_type": " ".join(str(e[3]) for e in events),
    }
