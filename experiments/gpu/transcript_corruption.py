"""Tier 1 Step 3's corruption injector (PHASE2_PLAN.md) -- takes a VALIDATED
real transcript's note events and makes a minimal, transcriber-plausible edit
so that correctly reasoning over the corrupted report yields a specific,
known WRONG answer. Same manipulation as the ICASSP paper's synthetic-report
corruption; applied here to real transcriber output instead of synthetic
ground truth.

Depth is NOT reinvented here -- it reuses the depth-graded presentation
`eval_format_sweep_realtool.py` already built for the (separate) format-sweep
axis: F1 (conclusion stated outright) = depth 0, F2 (one atomic measurement,
one theory step from the conclusion) = depth 1, F4 (the full multi-field
report, two steps away) = depth 2, F5 (F4 + irrelevant fields, three steps --
more to filter before deriving) = depth 3, Gemini-only per the plan (open
models already floor out by depth 2 in the ICASSP results). Corrupting the
FIELDS once and handing them to the existing FMT formatters keeps the
presentation identical to every other condition in this project -- only the
underlying measurement is now false.

  scratchpad/verify_env/bin/python transcript_corruption.py --selftest
"""
import argparse
import sys
from pathlib import Path

import numpy as np

GPU = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(GPU.parent / "analysis"))
from transcriber_extractors import (  # noqa: E402
    extract_structure, extract_modulation, estimate_key_from_notes, _hz_to_pc)
from mir_extractors import _PC  # noqa: E402

DEPTH_FORMAT = {0: "F1_verbatim_answer", 1: "F2_atomic_measure",
                2: "F4_multifact_report", 3: "F5_multifact_distr"}


def corrupt_structure(note_events: list[dict], duration: float, target_returns: bool) -> list[dict]:
    """Transplant section 3's pitch content from whichever donor section
    forces `meta["returns"] == target_returns` -- a minimal edit (pitches
    only, same onsets/durations/note count) a real transcriber's own error
    profile could plausibly produce (wrong pitch, right rhythm)."""
    third = duration / 3
    t2 = 2 * third
    sec1 = [ev for ev in note_events if ev["onset"] < third]
    sec2 = [ev for ev in note_events if third <= ev["onset"] < t2]
    donor = sec1 if target_returns else sec2
    donor = donor or note_events
    donor_hz = [ev["hz"] for ev in donor if ev.get("hz")]
    if not donor_hz:
        return note_events
    out, di = [], 0
    for ev in note_events:
        if ev["onset"] >= t2:
            new_ev = dict(ev)
            new_ev["hz"] = donor_hz[di % len(donor_hz)]
            di += 1
            out.append(new_ev)
        else:
            out.append(ev)
    return out


def corrupt_modulation(note_events: list[dict], duration: float, target_mode: str) -> list[dict]:
    """Flip the second half's major/minor quality by shifting every note
    sitting on the local chord's third by one semitone (major<->minor third)
    -- the smallest edit that actually changes mode, not a single stray note
    a transcriber could plausibly have mis-pitched by a semitone."""
    mid = duration / 2
    second_half = [ev for ev in note_events if ev["onset"] >= mid]
    key2, _ = estimate_key_from_notes(second_half)
    tonic_pc = _PC.index(key2.split()[0])
    want_major = target_mode == "major"
    out = []
    for ev in note_events:
        if ev["onset"] < mid or not ev.get("hz"):
            out.append(ev)
            continue
        rel = (_hz_to_pc(ev["hz"]) - tonic_pc) % 12
        new_ev = dict(ev)
        if want_major and rel == 3:        # minor third -> major third
            new_ev["hz"] = ev["hz"] * 2 ** (1 / 12)
        elif (not want_major) and rel == 4:  # major third -> minor third
            new_ev["hz"] = ev["hz"] * 2 ** (-1 / 12)
        out.append(new_ev)
    return out


CORRUPT = {"structure": corrupt_structure, "modulation": corrupt_modulation}
EXTRACT = {"structure": extract_structure, "modulation": extract_modulation}


def corrupted_report_at_depth(phenom: str, note_events: list[dict], duration: float,
                              wrong_target, depth: int) -> dict:
    """Returns {"note_events": corrupted list, "fields": .., "verdict": ..,
    "meta": .., "report_text": the depth-graded string}. `wrong_target` is
    `target_returns` (bool) for structure, `target_mode` (str) for modulation
    -- whatever value is the OPPOSITE of the real transcript's true verdict,
    chosen by the caller so the corrupted report supports a specific, known
    wrong answer rather than an arbitrary one."""
    from eval_format_sweep_realtool import _fmt_structure, _fmt_modulation  # noqa: E402 (lazy: avoids
    FMT = {"structure": _fmt_structure, "modulation": _fmt_modulation}      # pulling in torch at import time)

    corrupted_events = CORRUPT[phenom](note_events, duration, wrong_target)
    fields, verdict, meta = EXTRACT[phenom](corrupted_events, duration)
    fmt_key = DEPTH_FORMAT[depth]
    report_text = FMT[phenom](fields, verdict)[fmt_key]
    return {"note_events": corrupted_events, "fields": fields, "verdict": verdict,
            "meta": meta, "depth": depth, "format": fmt_key, "report_text": report_text}


def _selftest():
    dur = 12.0
    notes_abc = (
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(0, 4) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(4, 8) for hz in (329.63, 415.30, 493.88)] +
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(8, 12) for hz in (293.66, 369.99, 440.00)]
    )
    _, true_verdict, true_meta = extract_structure(notes_abc, dur)
    assert not true_meta["returns"], f"fixture should be through-composed to start: {true_verdict}"

    for depth in (0, 1, 2, 3):
        res = corrupted_report_at_depth("structure", notes_abc, dur, True, depth)
        assert res["meta"]["returns"], f"depth {depth}: corruption failed to force ABA, got {res['meta']}"
        print(f"[selftest] structure depth {depth} ({res['format']}): {res['report_text'][:90]}")
    print("[selftest] structure corruption: OK, all 4 depths force the opposite verdict")

    dur2 = 8.0
    notes_major = (
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in np.arange(0, 4, 1.0) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in np.arange(4, 8, 1.0) for hz in (261.63, 329.63, 392.00)]
    )
    _, _, true_meta2 = extract_modulation(notes_major, dur2, n_bars=8)
    assert true_meta2["new_mode"] == "major", f"fixture should be major to start: {true_meta2}"

    for depth in (0, 1, 2, 3):
        res = corrupted_report_at_depth("modulation", notes_major, dur2, "minor", depth)
        assert res["meta"]["new_mode"] == "minor", f"depth {depth}: corruption failed to force minor, got {res['meta']}"
        print(f"[selftest] modulation depth {depth} ({res['format']}): {res['report_text'][:90]}")
    print("[selftest] modulation corruption: OK, all 4 depths force the opposite verdict")
    print("[selftest] ALL CORRUPTION CHECKS PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
