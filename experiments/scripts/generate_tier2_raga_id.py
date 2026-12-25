"""Tier 2 (PHASE2_PLAN.md), test #1 -- the raga ID ladder (central test).
Depth 0 states the raga outright; depth 1 gives only tonic + svara set
(deliberately ambiguous -- the model has to decide whether it's reading a
Western mode or a Carnatic raga); depth 2 would add the one gamaka/phrase
detail that actually resolves it. Two parallel sub-conditions at depth 1:

  1a (cross-cultural equivalence confusion) -- the svara set given has an
      exact, validated Western-mode equivalent (RAGA_MODE_TABLE below, worked
      out and confirmed by Rupali 2026-11-26). Fully built here.
  1b (within-Carnatic allied-raga confusion) -- the svara set matches an
      allied raga with no Western analogue. NOT buildable yet: PHASE2_PLAN.md
      flags the actual raga pairs as "TBD with Rupali" -- picking them needs
      Carnatic domain judgment this script doesn't have. `ALLIED_RAGA_PAIRS`
      below is an empty, documented slot -- build_conditions() skips 1b
      cleanly (not silently) until it's filled in.

Depth 2 (the gamaka/characteristic-phrase detail) is ALSO left as an
explicit, documented gap, not guessed: it needs the same gamaka-type
detection capability test #2 (generate_tier2_gamaka.py) needs, and
PHASE2_PLAN.md is explicit that no automated tool or published dataset does
this -- "Rupali hand-authors herself." Depth-2 items need a human-supplied
`phrase_detail` string per item (same authoring discipline as the gamaka
test); until supplied, build_conditions() only emits d0/d1a (and d1b once
its pairs exist), never a fabricated d2.

REAL WIRING, UNEXECUTED: needs Saraga audio (not downloaded yet, per
PHASE2_PLAN.md's locked-datasets table and the 2026-12-25 access-pending
confirmation) and compIAM installed. The svara-set-from-audio computation
(`svara_set_from_contour`) and the ambiguity-table lookup are pure and
selftested now; `build_item` (which touches real audio via saraga_loader/
carnatic_tools) is not.

  python scripts/generate_tier2_raga_id.py --selftest
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Validated melakarta/janya <-> Western-mode equivalence table, verbatim from
# PHASE2_PLAN.md (worked out and confirmed correct by Rupali, 2026-11-26).
# semitones: pitch classes present, relative to tonic (S=0 fixed). Locrian
# is a deliberate omission here -- PHASE2_PLAN.md: "no melakarta can
# represent this," a citable negative result, not a raga-ID item.
RAGA_MODE_TABLE = [
    # (western_mode, semitones, carnatic_swaras, raga, confidence)
    ("Major (Ionian)", (0, 2, 4, 5, 7, 9, 11), "S R2 G3 M1 P D2 N3", "Shankarabharanam", "high"),
    ("Dorian", (0, 2, 3, 5, 7, 9, 10), "S R2 G2 M1 P D2 N2", "Kharaharapriya", "high"),
    ("Phrygian", (0, 1, 3, 5, 7, 8, 10), "S R1 G2 M1 P D1 N2", "Hanumatodi", "medium"),
    ("Lydian", (0, 2, 4, 6, 7, 9, 11), "S R2 G3 M2 P D2 N3", "Kalyani", "high"),
    ("Mixolydian", (0, 2, 4, 5, 7, 9, 10), "S R2 G3 M1 P D2 N2", "Harikambhoji", "medium"),
    ("Aeolian (natural minor)", (0, 2, 3, 5, 7, 8, 10), "S R2 G2 M1 P D1 N2", "Natabhairavi", "medium-high"),
    ("Harmonic minor", (0, 2, 3, 5, 7, 8, 11), "S R2 G2 M1 P D1 N3", "Keeravani", "high"),
    ("Major pentatonic", (0, 2, 4, 7, 9), "S R2 G3 P D2", "Mohanam", "high"),
    ("Minor pentatonic", (0, 3, 5, 7, 10), "S G2 M1 P N2", "Shuddha Dhanyasi", "high"),
]
RAGA_BY_NAME = {row[3]: row for row in RAGA_MODE_TABLE}

# 1b's within-Carnatic allied-raga pairs (no Western analogue) -- TBD with
# Rupali per PHASE2_PLAN.md. Deliberately empty; fill in as
# [("raga_a", "raga_b"), ...] once picked. build_conditions() skips 1b
# entirely while this is empty, rather than guessing a pair.
ALLIED_RAGA_PAIRS: list[tuple[str, str]] = []


def svara_set_from_contour(times, freqs_hz, tonic_hz: float, min_coverage_s: float = 0.3) -> set[int]:
    """Which of the 12 pitch classes (0=tonic) are actually sung for at
    least `min_coverage_s` seconds total, from a real pitch contour --
    the audio-grounded check that a recording's measured svara set matches
    its Saraga raga label before trusting it as an item (same discipline as
    Tier 1's transcriber-accuracy validation: don't let a labeling error
    masquerade as a model failure)."""
    import numpy as np
    times = np.asarray(times, dtype=float)
    freqs = np.asarray(freqs_hz, dtype=float)
    voiced = freqs > 0
    if not voiced.any():
        return set()
    cents = 1200.0 * np.log2(freqs[voiced] / tonic_hz)
    pc = np.round(cents / 100.0).astype(int) % 12
    # approximate per-frame duration from consecutive timestamps (robust to
    # irregular hop sizes; falls back to a uniform estimate for the last frame)
    t = times[voiced]
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.01))
    dt = np.clip(dt, 0, 1.0)  # guard against spurious large gaps counting as "coverage"
    coverage = {}
    for p, d in zip(pc, dt):
        coverage[int(p)] = coverage.get(int(p), 0.0) + float(d)
    return {p for p, cov in coverage.items() if cov >= min_coverage_s}


def verify_against_table(measured_pcs: set[int], raga: str, min_overlap: float = 0.7) -> bool:
    """Does the measured svara set agree well enough with the table's
    theoretical set for `raga` to trust this recording as a 1a item?
    (fraction of the theoretical set that was actually measured, >= 70% by
    default -- real performances ornament around notes and won't hit every
    svara in a short window, so this isn't an exact-set match.)"""
    _, semitones, _, _, _ = RAGA_BY_NAME[raga]
    theoretical = set(semitones)
    if not theoretical:
        return False
    return len(measured_pcs & theoretical) / len(theoretical) >= min_overlap


def format_d0_report(raga: str) -> str:
    return f"raga: {raga}"


def format_d1_report(tonic_hz: float, raga: str) -> str:
    _, _, swaras, _, _ = RAGA_BY_NAME[raga]
    return f"tonic: {tonic_hz:.1f} Hz\nsvara_set (relative to tonic): {swaras}"


def build_item(item_id: str, raga: str, data_home: str | None = None):
    """ADAPTATION SEAM (real audio + compIAM needed, see module docstring):
    pulls a Saraga recording labeled `raga`, its aalapana section (per
    PHASE2_PLAN.md's item-construction note -- no tala/lyrics in the way),
    tonic, and pitch contour; verifies the measured svara set against
    RAGA_MODE_TABLE before building the d0/d1a report. Returns None (with a
    clear printed reason) rather than a fabricated item if verification
    fails -- a mislabeled or noisy recording shouldn't silently become a
    bad test item."""
    from musicprobe.saraga_loader import SaragaDataset
    from musicprobe.carnatic_tools import extract_pitch_contour

    if raga not in RAGA_BY_NAME:
        raise ValueError(f"{raga!r} has no Western-mode equivalent in RAGA_MODE_TABLE -- "
                         "not a valid 1a item (use a raga from that table).")

    ds = SaragaDataset(data_home=data_home)
    candidates = ds.tracks_by_raga(raga)
    if not candidates:
        print(f"[build_item] no Saraga recording labeled {raga!r} found -- skipping {item_id}")
        return None
    track = ds.track(candidates[0])
    window = ds.section_window(track, "aalapana")
    if window is None:
        print(f"[build_item] {candidates[0]!r} has no aalapana section -- skipping {item_id}")
        return None
    start, end = window

    tonic_hz = ds.tonic_hz(track)
    times, freqs = extract_pitch_contour(Path(track.audio_path))
    import numpy as np
    mask = (times >= start) & (times <= end)
    measured = svara_set_from_contour(times[mask], freqs[mask], tonic_hz)
    if not verify_against_table(measured, raga):
        print(f"[build_item] measured svara set for {candidates[0]!r} doesn't match {raga!r}'s "
              f"theoretical set well enough (measured pitch classes: {sorted(measured)}) -- "
              f"skipping {item_id} rather than trust a possibly mislabeled/noisy recording")
        return None

    return {
        "item_id": item_id,
        "raga": raga,
        "track_id": candidates[0],
        "audio_path": str(track.audio_path),
        "section_window": [start, end],
        "tonic_hz": tonic_hz,
        "ground_truth": raga,
        "d0_report": format_d0_report(raga),
        "d1a_report": format_d1_report(tonic_hz, raga),
    }


def build_conditions(item: dict) -> dict[str, dict]:
    """{condition_name: {"prompt_extra": str|None, "with_audio": bool}}.
    Only emits conditions this project can actually support right now --
    see module docstring for d1b/d2's documented gaps."""
    conds = {
        "audio": {"prompt_extra": None, "with_audio": True},
        "d0": {"prompt_extra": item["d0_report"], "with_audio": False},
        "d1a": {"prompt_extra": item["d1a_report"], "with_audio": False},
    }
    # d1b would go here, built from ALLIED_RAGA_PAIRS -- not reachable today
    # since that list starts empty (see module docstring: pairs are TBD with
    # Rupali, not something this script can pick on its own).
    if item.get("phrase_detail"):
        conds["d2"] = {"prompt_extra": item["d1a_report"] + "\n" + item["phrase_detail"],
                       "with_audio": False}
    return conds


QUESTION = "What raga is this performance in?"


def _selftest():
    """Pure logic only: table lookup, svara-set-from-contour, verification,
    report formatting, condition building. No Saraga audio or compIAM
    needed -- see module docstring for what still is untested."""
    import numpy as np

    assert RAGA_BY_NAME["Kalyani"][1] == (0, 2, 4, 6, 7, 9, 11)
    print("[selftest] RAGA_MODE_TABLE lookup: OK")

    # synthetic Kalyani-like contour: tonic (220Hz) + a few scale degrees,
    # each held long enough to count as "covered"
    tonic = 220.0
    semitones = RAGA_BY_NAME["Kalyani"][1]
    times, freqs = [], []
    t = 0.0
    for semi in semitones:
        hz = tonic * 2 ** (semi / 12)
        for _ in range(20):  # 20 frames * 0.02s = 0.4s, above min_coverage_s=0.3
            times.append(t); freqs.append(hz); t += 0.02
    measured = svara_set_from_contour(np.array(times), np.array(freqs), tonic)
    assert measured == set(semitones), measured
    print("[selftest] svara_set_from_contour recovers the exact scale from a clean synthetic "
          "contour: OK ->", sorted(measured))

    assert verify_against_table(measured, "Kalyani") is True
    assert verify_against_table({0, 1}, "Kalyani") is False  # wildly wrong set
    print("[selftest] verify_against_table accepts a matching set, rejects a wrong one: OK")

    d0 = format_d0_report("Kalyani")
    d1 = format_d1_report(tonic, "Kalyani")
    assert d0 == "raga: Kalyani"
    assert "S R2 G3 M2 P D2 N3" in d1 and "Kalyani" not in d1, (
        "d1 must NOT leak the raga name -- that's the whole point of the ambiguity test")
    print("[selftest] d0/d1a report formatting (d1 withholds the raga name): OK")

    fake_item = {"raga": "Kalyani", "d0_report": d0, "d1a_report": d1}
    conds = build_conditions(fake_item)
    assert set(conds) == {"audio", "d0", "d1a"}, (
        "d2/d1b must be ABSENT, not fabricated, while their ground truth doesn't exist yet")
    print("[selftest] build_conditions omits d1b/d2 until their ground truth exists "
          "(documented gap, not silently faked): OK ->", sorted(conds))

    fake_item_with_phrase = {**fake_item, "phrase_detail": "characteristic phrase: S G3 M2 P"}
    conds2 = build_conditions(fake_item_with_phrase)
    assert "d2" in conds2
    print("[selftest] build_conditions DOES emit d2 once a phrase_detail is supplied: OK")

    print("[selftest] ALL RAGA_ID CHECKS PASSED (build_item itself needs real Saraga audio + "
          "compIAM -- see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
