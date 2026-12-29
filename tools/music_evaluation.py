"""Render a repeatable multitrack suite and measure aligned separator outputs."""

import argparse
import json
from pathlib import Path
import time
import sys

import numpy as np
import torch
from scipy.io import wavfile

from comfy import model_management as mm
from comfy.ldm.htdemucs.pipeline import DemucsSeparator
from comfy.ldm.stem_fission.pipeline import StemSeparator
from comfy.score_render import render

RATE = 44100
# Tempo, bass and harmony programs, snare positions and offbeat delay (beats).
STYLES = {
    "pop": (112, 33, 0, (1, 3), 0),
    "dance": (128, 38, 81, (1, 3), 0),
    "orchestra": (88, 43, 48, (3,), 0),
    "acoustic": (96, 32, 25, (1, 3), 0),
    "rock": (144, 34, 30, (1, 3), 0),
    "hiphop": (80, 39, 4, (1, 3), 0.08),
    "jazz": (132, 32, 0, (1, 3), 1 / 6),
}


def arrangement(style, bars):
    bpm, bass, chords, snares, swing = STYLES[style]

    def sample(beat):
        return round(beat * 60 * RATE / bpm)

    parts = {"bass": [], "drums": [], "other": []}

    def note(part, program, pitch, beat, length, velocity):
        parts[part].append(
            dict(program=program, pitch=pitch, start=sample(beat), end=sample(beat + length), velocity=velocity)
        )

    for bar in range(bars):
        root, third = [(36, 4), (33, 3), (29, 4), (31, 4)][bar % 4]
        for i in range(4):
            beat = 4 * bar + i
            note("bass", bass, root + [0, 7, 12, 7][i], beat, 0.8, 92)
            note("drums", 128, 36 if i not in snares else 38, beat, 0.2, 107)
            if style == "dance" and i in snares:
                note("drums", 128, 36, beat, 0.2, 108)
            for t in [beat, beat + 0.5 + swing]:
                note("drums", 128, 42, t, 0.1, 60 if t == beat else 44)
        for start in [0, 2 + swing]:
            for interval in [0, third, 7]:
                note("other", chords, root + 24 + interval, 4 * bar + start, 1.6, 77)
    return {
        part: dict(notes=notes, samples=sample(4 * bars), sample_rate=RATE, bpm=bpm, program=0)
        for part, notes in parts.items()
    }


def fixtures(folder, bank, bars):
    for style in STYLES:
        directory = folder / style
        directory.mkdir(exist_ok=False, parents=True)
        scores = arrangement(style, bars)
        (directory / "notes.json").write_text(json.dumps(scores))
        parts = []
        for name, score in scores.items():
            x = render(score, bank, RATE, 0.35, 1, False)["waveform"][0].numpy().T
            wavfile.write(directory / (name + ".wav"), RATE, x)
            parts.append(x)
        wavfile.write(directory / "mix.wav", RATE, sum(parts))


def metrics(reference, estimate, mixture=None):
    if reference.shape != estimate.shape or not reference.size:
        raise ValueError("Provide aligned nonempty recordings with identical dimensions")
    x, y = reference.astype(np.float64), estimate.astype(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.any(x):
        raise ValueError("Signals must be finite and the reference audible")

    def energy(w):
        return np.square(w).sum()

    def ratio(a, b):
        return float(10 * np.log10(max(energy(a), 1e-20) / max(energy(b), 1e-20)))

    error = x - y
    dx = np.diff(x, axis=0)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    projection = x * ((x * y).sum() / max(energy(x), 1e-20))
    result = {
        "sdr_db": ratio(reference.astype(np.float64), error),
        "si_sdr_db": ratio(projection, y - projection) if np.any(projection) else None,
        "difference_sdr_db": ratio(dx, np.diff(error, axis=0)),
    }
    if mixture is not None:
        # Measure the residual aligned with the rest of the mix, after removing the target component.
        other = mixture.astype(np.float64) - reference
        other -= other.mean(axis=0)
        other -= x * ((other * x).sum() / max(energy(x), 1e-20))
        if energy(other) > 1e-20:
            leakage = other * ((other * y).sum() / energy(other))
            result["leakage_db"] = ratio(leakage, x)
    return result


def note_metrics(expected, actual, tolerance=0.05):
    """One-to-one pitch and onset matching within tolerance, scored separately from instrument and duration."""

    def events(score):
        for note in score["notes"]:
            rate = score["sample_rate"]
            yield (note["start"] / rate, note["end"] / rate, note["pitch"], note.get("program", score["program"]))

    truth = sorted(events(expected))
    predicted = sorted(events(actual))
    used = set()
    offsets = []
    programs = []
    for start, end, pitch, program in truth:
        candidates = [
            (abs(t - start), idx)
            for idx, (t, _, key, _) in enumerate(predicted)
            if idx not in used and pitch == key and abs(t - start) <= tolerance
        ]
        if candidates:
            _, idx = min(candidates)
            used.add(idx)
            offsets.append(abs(predicted[idx][1] - end))
            programs.append(predicted[idx][3] == program)
    return dict(
        note_f1=2 * len(used) / max(1, len(truth) + len(predicted)),
        median_offset_error_ms=1000 * float(np.median(offsets)) if offsets else None,
        program_accuracy=sum(programs) / len(used) if used else None,
    )


def evaluate(folder, model_path, target, quality):
    use_cuda = mm.get_torch_device().type == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if model_path.name.startswith("htdemucs"):
        model = DemucsSeparator.load(str(model_path), target)
    else:
        model = StemSeparator.load(str(model_path), target, quality)
    for path in sorted(folder.glob("*/mix.wav")):
        rate, wave = wavfile.read(path)
        if wave.dtype != np.float32 or wave.ndim != 2 or wave.shape[1] != 2:
            raise ValueError("Use stereo float32 WAV files")
        outputs = model.separate(torch.from_numpy(wave.T.copy()), rate)
        elapsed = time.perf_counter() - started
        report = dict(
            name=path.parent.name,
            seconds=elapsed,
            rtf=elapsed * rate / len(wave),
            peak_cuda_bytes=torch.cuda.max_memory_allocated() if use_cuda else None,
        )
        for name, y in outputs.items():
            reference = path.with_name(name + ".wav")
            if reference.exists():
                sr, x = wavfile.read(reference)
                if sr != rate:
                    raise ValueError("Mismatched sample rates")
                report[name] = metrics(x, y.cpu().numpy().T, wave)
        sys.stdout.write(json.dumps(report, allow_nan=False) + "\n")
        sys.stdout.flush()
        started = time.perf_counter()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--soundfont", type=Path)
    parser.add_argument("--bars", type=int, default=4, choices=range(1, 129))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--target", default="all")
    parser.add_argument("--quality", default="highest", choices=["medium", "high", "highest"])
    args = parser.parse_args()
    if args.soundfont:
        fixtures(args.folder, args.soundfont, args.bars)
    if args.model:
        evaluate(args.folder, args.model, args.target, args.quality)
