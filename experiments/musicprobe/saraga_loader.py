"""Tier 2 (PHASE2_PLAN.md) -- thin wrapper over mirdata's `saraga_carnatic`
loader (249 recordings, Zenodo 4301737 v1.5). Exposes exactly what Tier 2's
three tests need: raga/tala lookup, tonic, pitch contour, and section
windows (aalapana/pallavi/etc. -- Saraga's own internal structure, pulled by
*label string* so item generators can grab the section that isolates the
skill being tested, per PHASE2_PLAN.md's "Saraga's internal structure
matters for item construction").

REAL WIRING, UNEXECUTED: Saraga audio is not downloaded anywhere yet (user
confirmed 2026-12-25 -- access pending, same situation MedleyDB was in
before). `mirdata.initialize("saraga_carnatic", data_home=...)` is the real,
correct call (same pattern already used and selftest-passing in
`real_music_medleydb.py` for MedleyDB) -- it just has nothing to point at
yet. Everything in this file that doesn't need real audio on disk (section-
window lookup, raga/tala name extraction with its one necessary caveat
below) is tested via `--selftest` against a fake mirdata Dataset/Track, so
only the actual data download is missing, not working code.

ONE GENUINE UNRESOLVED SCHEMA QUESTION, flagged rather than guessed: Saraga's
`metadata["raaga"]`/`metadata["taala"]` are lists of dicts whose exact KEY
NAMES (e.g. "name" vs "common_name") live in Saraga's own JSON files, not in
mirdata's code -- mirdata treats them as opaque passthroughs
(`json.load(fhandle)`, no schema). Nobody on this project has downloaded
Saraga yet, so this can't be confirmed by reading code. `_first_name()`
below tries the most likely key names in priority order and raises a loud,
specific error showing the actual dict if none match -- fix is a one-line
key-name change once real data reveals the true schema, not a redesign.

  python -m musicprobe.saraga_loader --selftest
"""
import argparse
from pathlib import Path

_NAME_KEYS = ("name", "common_name", "raaga", "taala")  # priority order, see module docstring


def _first_name(entries: list[dict] | None, kind: str) -> str | None:
    """First raga/tala name out of Saraga's `metadata["raaga"/"taala"]` list
    (a track can have more than one, e.g. a ragamalika -- callers that need
    all of them should read `entries` directly instead)."""
    if not entries:
        return None
    d = entries[0]
    for k in _NAME_KEYS:
        if k in d and d[k]:
            return str(d[k])
    raise KeyError(
        f"none of {_NAME_KEYS} found in a Saraga {kind} entry: {d!r} -- Saraga's real "
        "metadata schema differs from what's guessed here (never downloaded to confirm "
        "against). Add the real key name to _NAME_KEYS above.")


class SaragaDataset:
    """Initialized once per process; wraps a mirdata Dataset + Track pair so
    callers never touch mirdata's API shape directly (keeps the ADAPTATION
    SEAM to one file if that API changes)."""

    def __init__(self, data_home: str | None = None):
        import mirdata
        self.ds = mirdata.initialize("saraga_carnatic", data_home=data_home)

    def track_ids(self) -> list[str]:
        return list(self.ds.track_ids)

    def track(self, track_id: str):
        return self.ds.track(track_id)

    def raga_name(self, track) -> str | None:
        return _first_name(track.metadata.get("raaga") if track.metadata else None, "raaga")

    def tala_name(self, track) -> str | None:
        return _first_name(track.metadata.get("taala") if track.metadata else None, "taala")

    def tracks_by_raga(self, raga_name: str) -> list[str]:
        """Linear scan over all tracks -- fine at Saraga's scale (249
        recordings); cache the result yourself if calling this in a loop."""
        out = []
        for tid in self.track_ids():
            tr = self.track(tid)
            try:
                if (self.raga_name(tr) or "").strip().lower() == raga_name.strip().lower():
                    out.append(tid)
            except KeyError:
                continue
        return out

    def section_window(self, track, label: str, occurrence: int = 0) -> tuple[float, float] | None:
        """(start, end) seconds of the `occurrence`-th section matching
        `label` (case-insensitive substring match, since Saraga's own label
        strings aren't normalized -- see module docstring), or None if no
        section annotation exists or no match is found. Use this to pull
        e.g. the aalapana for raga/gamaka items, or kalpana/chitta swaram
        for swara-ID-flavored items, per PHASE2_PLAN.md's item-construction
        note."""
        sections = track.sections
        if sections is None:
            return None
        hits = [i for i, lab in enumerate(sections.labels) if label.lower() in lab.lower()]
        if occurrence >= len(hits):
            return None
        idx = hits[occurrence]
        start, end = sections.intervals[idx]
        return float(start), float(end)

    def tonic_hz(self, track) -> float | None:
        return track.tonic

    def pitch_contour_hz(self, track, voiced_only: bool = True):
        """(times, frequencies) arrays from Saraga's own pitch annotation
        (vocal-specific `pitch_vocal` if present, else the mix-level
        `pitch`). Unvoiced frames (freq <= 0) are dropped if `voiced_only`."""
        pitch = track.pitch_vocal if getattr(track, "pitch_vocal", None) is not None else track.pitch
        if pitch is None:
            return None, None
        times, freqs = pitch.times, pitch.frequencies
        if voiced_only:
            mask = freqs > 0
            times, freqs = times[mask], freqs[mask]
        return times, freqs


def _selftest():
    """Fake mirdata Dataset/Track -- no real Saraga download needed. Verifies
    raga/tala name extraction (including the documented failure mode for an
    unrecognized key), section-window lookup, and tracks_by_raga filtering."""
    import numpy as np

    class _FakeSections:
        def __init__(self, intervals, labels):
            self.intervals = np.array(intervals)
            self.labels = labels

    class _FakeTrack:
        def __init__(self, metadata, sections=None, tonic=220.0):
            self.metadata = metadata
            self.sections = sections
            self.tonic = tonic
            self.pitch_vocal = None
            self.pitch = None

    class _FakeDataset:
        def __init__(self, tracks):
            self._tracks = tracks

        @property
        def track_ids(self):
            return list(self._tracks)

        def track(self, tid):
            return self._tracks[tid]

    good_track = _FakeTrack(
        metadata={"raaga": [{"name": "Kalyani"}], "taala": [{"name": "Adi"}]},
        sections=_FakeSections([[0.0, 30.0], [30.0, 90.0], [90.0, 150.0]],
                               ["Aalapana", "Pallavi", "Kalpana Swaram"]))
    bad_key_track = _FakeTrack(metadata={"raaga": [{"totally_unknown_key": "Kalyani"}]})

    ds = SaragaDataset.__new__(SaragaDataset)  # skip __init__ (no mirdata/data_home needed)
    ds.ds = _FakeDataset({"good": good_track, "other_raga": _FakeTrack(
        metadata={"raaga": [{"name": "Bhairavi"}]})})

    assert ds.raga_name(good_track) == "Kalyani"
    assert ds.tala_name(good_track) == "Adi"
    print("[selftest] raga_name/tala_name extraction: OK")

    try:
        ds.raga_name(bad_key_track)
        raise AssertionError("expected a loud KeyError for an unrecognized metadata key")
    except KeyError as e:
        print(f"[selftest] unrecognized metadata key fails loudly (expected): {e}")

    assert ds.tracks_by_raga("kalyani") == ["good"]  # case-insensitive
    assert ds.tracks_by_raga("mohanam") == []
    print("[selftest] tracks_by_raga filtering (case-insensitive, no false positives): OK")

    assert ds.section_window(good_track, "aalapana") == (0.0, 30.0)
    assert ds.section_window(good_track, "kalpana swaram") == (90.0, 150.0)
    assert ds.section_window(good_track, "nonexistent section") is None
    print("[selftest] section_window lookup (by label substring): OK")

    print("[selftest] ALL SARAGA_LOADER CHECKS PASSED (mirdata.initialize() itself needs "
          "the real Saraga download -- see module docstring; SaragaDataset.__init__ is a "
          "two-line pass-through and isn't separately exercised here)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
