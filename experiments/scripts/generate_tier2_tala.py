"""Tier 2 (PHASE2_PLAN.md), test #3 -- tala graded pair, pallavi vs. kalpana
swaram (supporting, calibration check). Depth 0 states the tala; depth 1
gives only onset timestamps and the model must infer the cycle. Run on a
section with clear downbeats (pallavi) and one with freer rhythm within the
same tala framework (kalpana swaram) -- a matched pair with a KNOWN
difficulty ordering (pallavi easier, per Rupali's call in PHASE2_PLAN.md).
Not a cross-cultural claim on its own -- confirms the depth methodology
produces a sensible gradient where the answer is already known.

Two timestamp sources for depth 1, both included since they're cheap and
mirror Tier 1's oracle/real-tool split:
  - "oracle" -- Saraga's own annotated sama (downbeat) positions.
  - "tool"   -- compIAM's Carnatic meter tracker's own detected pulses
    (the real-tool arm; will have its own tracking errors, which is the
    point -- a real tool's imperfection is part of what Tier 1-style
    analysis studies).

REAL WIRING, UNEXECUTED: needs Saraga audio (not downloaded yet) and
compIAM installed. Report formatting and the pallavi/kalpana-swaram section
selection logic are pure and selftested now.

  python scripts/generate_tier2_tala.py --selftest
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

QUESTION = "What tala (rhythmic cycle) is this section in?"


def format_d0_report(tala: str) -> str:
    return f"tala: {tala}"


def format_d1_report(onset_timestamps: list[float]) -> str:
    """Onsets only, no tala name, no cycle-length hint -- the model has to
    infer the cycle from spacing alone."""
    ts = ", ".join(f"{t:.2f}" for t in onset_timestamps)
    return f"onset_timestamps_seconds: [{ts}]"


def select_section_pair(ds, track) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """(pallavi_window, kalpana_swaram_window) from a track's Saraga section
    annotations -- None for either if that section doesn't occur in this
    recording (not every piece has a kalpana swaram)."""
    pallavi = ds.section_window(track, "pallavi")
    kalpana = ds.section_window(track, "kalpana swaram")
    return pallavi, kalpana


def oracle_onsets_in_window(track, start: float, end: float) -> list[float]:
    """Saraga's own annotated sama (downbeat) timestamps within [start, end],
    relative to the window start (0-based) -- matches the convention real-
    tool detections will also use (a model reading "onset_timestamps" has no
    access to absolute recording-clock time, only the clip it's given)."""
    sama = track.sama
    if sama is None:
        return []
    times = sama.times if hasattr(sama, "times") else sama.beat_times
    return sorted(float(t - start) for t in times if start <= t <= end)


def tool_onsets_in_window(audio_path, start: float, end: float, data_home: str | None = None) -> list[float]:
    """compIAM meter-tracker pulses within [start, end], window-relative --
    the real-tool arm. ADAPTATION SEAM: needs real audio + compIAM."""
    from musicprobe.carnatic_tools import track_meter
    pulses = track_meter(audio_path, data_home=data_home)
    return sorted(float(t - start) for t in pulses if start <= t <= end)


def build_item_conditions(tala: str, pallavi_onsets: list[float], kalpana_onsets: list[float]) -> dict:
    """Returns {"pallavi": {...}, "kalpana_swaram": {...}}, each with its own
    d0/d1/audio conditions -- kept as two separate items (not one) since
    they're a MATCHED PAIR with an expected difficulty gap, not duplicate
    measurements of the same thing."""
    out = {}
    for name, onsets in (("pallavi", pallavi_onsets), ("kalpana_swaram", kalpana_onsets)):
        out[name] = {
            "audio": {"prompt_extra": None, "with_audio": True},
            "d0": {"prompt_extra": format_d0_report(tala), "with_audio": False},
            "d1": {"prompt_extra": format_d1_report(onsets), "with_audio": False},
        }
    return out


def _selftest():
    """Pure logic only: report formatting, window-relative onset filtering.
    No real audio/compIAM/Saraga needed."""

    class _FakeBeatData:
        def __init__(self, times):
            self.times = times

    class _FakeTrack:
        def __init__(self, sama_times):
            self.sama = _FakeBeatData(sama_times)

    track = _FakeTrack(sama_times=[10.0, 12.0, 14.0, 16.0, 30.0])  # last one outside the window
    onsets = oracle_onsets_in_window(track, start=10.0, end=17.0)
    assert onsets == [0.0, 2.0, 4.0, 6.0], onsets  # window-relative, 30.0 excluded
    print("[selftest] oracle_onsets_in_window: window-relative, out-of-range excluded: OK ->", onsets)

    d0 = format_d0_report("Adi")
    d1 = format_d1_report(onsets)
    assert d0 == "tala: Adi"
    assert "Adi" not in d1 and "0.00, 2.00, 4.00, 6.00" in d1
    print("[selftest] d0/d1 report formatting (d1 withholds the tala name): OK")

    conds = build_item_conditions("Adi", pallavi_onsets=[0.0, 2.0, 4.0], kalpana_onsets=[0.3, 1.9, 4.4])
    assert set(conds) == {"pallavi", "kalpana_swaram"}
    assert set(conds["pallavi"]) == {"audio", "d0", "d1"}
    print("[selftest] build_item_conditions produces both halves of the matched pair: OK")

    no_track = _FakeTrack(sama_times=[])
    assert oracle_onsets_in_window(no_track, 0.0, 10.0) == []
    print("[selftest] empty sama annotation handled gracefully: OK")

    print("[selftest] ALL TALA CHECKS PASSED (select_section_pair/tool_onsets_in_window "
          "themselves need real Saraga audio + compIAM -- see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
