"""Tier 1 (PHASE2_PLAN.md) -- the same structure/modulation extraction
`mir_extractors.py` does on raw audio, but computed from a TRANSCRIBER's note
events instead. This is the one new adapter function the Tier 1 build spec
calls for: `real_transcript -> fields/verdict/meta`-shaped output, in exactly
the same shape as `mir_extractors.EXTRACT[phenom]`, so every downstream
consumer (the FMT formatters in `eval_format_sweep_realtool.py`, the
corruption injector, the eval runner) works on transcript-derived fields
without modification.

Deliberately does NOT re-touch any audio: these functions take a note-event
list (the `{"onset", "dur", "hz"}` triples already used as the training
target format in `musicprobe/transcription_target.py`, now carrying a real
transcriber's own notes instead of an audio-derived training target) plus the
clip duration, and nothing else. Reuses `_KK_MAJ`, `_KK_MIN`, `_PC`, `_TRIADS`
from `mir_extractors.py` verbatim (same Krumhansl profiles, same triad
templates) so the Western-tool verdict logic is identical whether the
underlying measurement came from raw chroma (mir_extractors) or from a
transcriber's note list (here) -- the comparison in Tier 1 is "real
transcript vs. real chroma extraction", not two different theories of what a
chord or a key is.

  scratchpad/verify_env/bin/python transcriber_extractors.py --selftest
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mir_extractors import _KK_MAJ, _KK_MIN, _PC, _TRIADS  # noqa: E402


def _hz_to_pc(hz: float) -> int:
    """Nearest pitch class (0=C .. 11=B), A440 reference."""
    midi = 69 + 12 * np.log2(hz / 440.0)
    return int(round(midi)) % 12


def _pc_duration_vector(note_events: list[dict]) -> np.ndarray:
    """Duration-weighted pitch-class histogram -- the note-event analogue of
    a chroma vector (chroma is energy-weighted per frame; this is
    duration-weighted per note, the natural equivalent for a symbolic
    transcript that has no frame-level energy to weight by)."""
    v = np.zeros(12)
    for ev in note_events:
        if ev.get("hz", 0) and ev["hz"] > 0:
            v[_hz_to_pc(ev["hz"])] += max(ev.get("dur", 0.0), 1e-6)
    return v


def _notes_in_window(note_events: list[dict], t0: float, t1: float) -> list[dict]:
    return [ev for ev in note_events if t0 <= ev["onset"] < t1]


def estimate_key_from_notes(note_events: list[dict]) -> tuple[str, float]:
    """Krumhansl-Schmuckler key of a note-event window -- identical profile
    correlation to `mir_extractors.estimate_key`, just fed a duration-weighted
    pitch-class vector instead of a chroma-frame mean."""
    v = _pc_duration_vector(note_events)
    if v.sum() <= 0:
        return "C major", 0.0
    v = (v - v.mean()) / (v.std() + 1e-9)
    best, best_r = None, -np.inf
    for tonic in range(12):
        for mode, prof in (("major", _KK_MAJ), ("minor", _KK_MIN)):
            r = np.corrcoef(np.roll(prof, tonic), v)[0, 1]
            if r > best_r:
                best_r, best = r, f"{_PC[tonic]} {mode}"
    return best, float(best_r)


def _chord_of_notes(note_events: list[dict]) -> str:
    v = _pc_duration_vector(note_events)
    if v.sum() <= 0:
        return "N.C."  # no chord -- no notes in this window
    v = v / (np.linalg.norm(v) + 1e-9)
    return max(_TRIADS, key=lambda k: v @ (_TRIADS[k] / np.linalg.norm(_TRIADS[k])))


# ---------- structure ----------

def extract_structure(note_events: list[dict], duration: float):
    """Same ternary/through-composed rule as `mir_extractors.extract_structure`
    (section 3 "returns" iff it's more like section 1 than section 2), but the
    three section windows are carved by note *onset time* against a
    duration-weighted pitch-class vector instead of raw chroma."""
    thirds = [(0, duration / 3), (duration / 3, 2 * duration / 3), (2 * duration / 3, duration)]
    vecs = []
    for (t0, t1) in thirds:
        v = _pc_duration_vector(_notes_in_window(note_events, t0, t1))
        vecs.append(v / (np.linalg.norm(v) + 1e-9) if v.sum() > 0 else v)
    s12 = float(vecs[0] @ vecs[1])
    s13 = float(vecs[0] @ vecs[2])
    s23 = float(vecs[1] @ vecs[2])
    fields = {"section1_vs_section2": round(s12, 2),
              "section1_vs_section3": round(s13, 2),
              "section2_vs_section3": round(s23, 2)}
    returns = (s13 - s23) > 0.0
    verdict = ("ternary / ABA -- the third section returns to the opening material"
               if returns else
               "through-composed -- the third section is new material")
    return fields, verdict, {"returns": bool(returns), "s13_minus_s23": round(s13 - s23, 3)}


# ---------- modulation ----------

def extract_modulation(note_events: list[dict], duration: float, n_bars: int = 16):
    """Same first-half-vs-second-half key estimate + per-bar chord track as
    `mir_extractors.extract_modulation`, sourced from note onsets/durations
    instead of a chroma-CQT frame sequence."""
    mid = duration / 2
    key1, r1 = estimate_key_from_notes(_notes_in_window(note_events, 0, mid))
    key2, r2 = estimate_key_from_notes(_notes_in_window(note_events, mid, duration))
    bar_len = duration / n_bars
    chords = []
    for b in range(n_bars):
        lo, hi = b * bar_len, (b + 1) * bar_len
        chords.append(_chord_of_notes(_notes_in_window(note_events, lo, hi)))
    fields = {"first_half_key": key1, "second_half_key": key2,
              "chord_report": ", ".join(f"bar{i+1}={ch}" for i, ch in enumerate(chords))}
    new_mode = key2.split()[1]
    verdict = f"modulates partway through; the new key ({key2}) is {new_mode}"
    return fields, verdict, {"new_mode": new_mode, "key1": key1, "key2": key2,
                             "r1": round(r1, 2), "r2": round(r2, 2)}


EXTRACT = {"structure": extract_structure, "modulation": extract_modulation}


def _selftest():
    """Synthetic note-event fixtures -- no audio, no transcriber needed.
    Mirrors mir_extractors._selftest's two checks (ternary structure,
    major-vs-minor modulation) but built directly as note events, since the
    point here is verifying the EXTRACTION math, not a real transcriber
    (that's eval_transcriber_accuracy.py's job, which needs real checkpoints
    and real ground-truth audio neither of which exist on this laptop)."""
    # structure: A (C major triad) - B (E major triad, unrelated) - A' (C major triad again)
    dur = 12.0
    notes_aba = (
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(0, 4) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(4, 8) for hz in (329.63, 415.30, 493.88)] +
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(8, 12) for hz in (261.63, 329.63, 392.00)]
    )
    fields, verdict, meta = extract_structure(notes_aba, dur)
    assert meta["returns"], f"expected ternary/ABA, got {verdict} ({fields})"
    print("[selftest] structure ABA: OK ->", verdict)

    notes_abc = (
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(0, 4) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(4, 8) for hz in (329.63, 415.30, 493.88)] +
        [{"onset": t, "dur": 1.0, "hz": hz} for t in range(8, 12) for hz in (293.66, 369.99, 440.00)]
    )
    fields, verdict, meta = extract_structure(notes_abc, dur)
    assert not meta["returns"], f"expected through-composed, got {verdict} ({fields})"
    print("[selftest] structure ABC (through-composed): OK ->", verdict)

    # modulation: first half C major, second half A minor
    dur = 8.0
    notes_mod = (
        [{"onset": t, "dur": 1.0, "hz": hz} for t in np.arange(0, 4, 1.0) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": t, "dur": 1.0, "hz": hz} for t in np.arange(4, 8, 1.0) for hz in (220.00, 261.63, 329.63)]
    )
    fields, verdict, meta = extract_modulation(notes_mod, dur, n_bars=8)
    assert meta["new_mode"] == "minor", f"expected second half minor, got {meta} ({fields})"
    print("[selftest] modulation (major->minor): OK ->", verdict)

    print("[selftest] ALL TRANSCRIBER-EXTRACTOR CHECKS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
