"""Standard MIDI File export from sample-timed events."""

import struct

PPQ = 960


def variable_length(number):
    if not 0 <= number <= 0x0FFFFFFF:
        raise ValueError("MIDI delta time out of range")
    data = [number & 127]
    while number > 127:
        number >>= 7
        data.append(128 | (number & 127))
    return bytes(reversed(data))


def encode_midi(score, pitch_bends=True):
    tempo = round(60000000 / score["bpm"])
    rate = score["sample_rate"]
    program = score["program"]

    def ticks(sample):
        return round(sample * PPQ * 1000000 / (rate * tempo))

    events = []
    free = {i: 0 for i in range(16) if i != 9}
    initialized = set()
    for note in sorted(score["notes"], key=lambda item: item["start"]):
        start = ticks(note["start"])
        stop = max(start + 1, ticks(note["end"]))
        channel = 0
        if pitch_bends:
            channel = next((c for c, t in free.items() if t <= start), None)
            if channel is None:
                raise ValueError("More than 15 simultaneous voices. Disable pitch bends for this score.")
            free[channel] = stop
        if channel not in initialized:
            initialized.add(channel)
            events.append((0, 0, bytes([192 + channel, program])))
            if pitch_bends:
                # RPN 0 sets pitch bend sensitivity to nine semitones.
                for order, (cc, value) in enumerate(((101, 0), (100, 0), (6, 9), (38, 0), (101, 127), (100, 127)), 1):
                    events.append((0, order, bytes([176 + channel, cc, value])))
        events.append((start, 10, bytes([144 + channel, note["pitch"], note["velocity"]])))
        events.append((stop, 7, bytes([128 + channel, note["pitch"], 0])))
        if pitch_bends:
            events.append((start, 8, bytes([224 + channel, 0, 64])))
            for sample, cents in note.get("bends", []):
                value = max(0, min(16383, 8192 + round(cents * 8192 / 900)))
                events.append(
                    (min(stop - 1, max(start, ticks(sample))), 9, bytes([224 + channel, value & 127, value >> 7]))
                )
    track = bytearray(b"\x00\xff\x51\x03" + tempo.to_bytes(3, "big"))
    previous = 0
    for tick, _, data in sorted(events, key=lambda item: item[:2]):
        track.extend(variable_length(tick - previous))
        track.extend(data)
        previous = tick
    track.extend(variable_length(max(0, ticks(score["samples"]) - previous)))
    track.extend(b"\xff\x2f\x00")
    return struct.pack(">4sIHHH4sI", b"MThd", 6, 0, 1, PPQ, b"MTrk", len(track)) + track
