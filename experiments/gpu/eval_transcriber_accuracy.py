"""Tier 1 Step 1 (PHASE2_PLAN.md) -- "verify the transcribers before trusting
them." Scores MT3 and MuScriptor against independent ground truth: exact MIDI
on the ICASSP synthetic battery, note annotations on GuitarSet, melody pitch
on the MedleyDB melody subset. This is the trust safeguard that separates a
*transcription-quality* failure from a *derivation-depth* failure -- without
it, a bad transcription and a real reasoning failure are indistinguishable
downstream (PHASE2_PLAN.md, Tier 1 trust safeguards).

Standard note-level F1 (mir_eval-style onset+pitch matching, reimplemented
here rather than pulling in mir_eval as a new dependency for two metrics):
a predicted note matches a reference note if their onsets are within
ONSET_TOL_S and their pitch is within PITCH_TOL_SEMITONES, greedy one-to-one
assignment by onset proximity.

  python eval_transcriber_accuracy.py --transcriber mt3 --dataset guitarset
  python eval_transcriber_accuracy.py --transcriber muscriptor --dataset medleydb --data-home /path

Writes results/transcriber_accuracy/{transcriber}_{dataset}.json: per-clip and
aggregate note-level precision/recall/F1. Clips used here must be EXCLUDED
from the Tier 1 derivation-depth eval set (no held-out leakage -- see
PHASE2_PLAN.md trust safeguards); this script's output manifest is the
source of truth for which clip IDs were spent on validation.
"""
import argparse
import json
import os
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(GPU.parent))
from musicprobe.config import EXP_ROOT, RESULTS_ROOT  # noqa: E402
from musicprobe.transcribe import transcribe  # noqa: E402

ONSET_TOL_S = 0.05
PITCH_TOL_SEMITONES = 0.5
OUT_DIR = RESULTS_ROOT / "transcriber_accuracy"
MEDLEYDB_CLIP_S = 30.0  # match GuitarSet's ~30s clip length so F1 is comparable across datasets
MEDLEYDB_SNIPPET_DIR = Path("stimuli") / "transcriber_accuracy_medleydb"  # relative to EXP_ROOT


def _hz_to_midi(hz: float) -> float:
    import math
    return 69 + 12 * math.log2(hz / 440.0)


def note_f1(pred_events: list[dict], ref_events: list[dict],
           onset_tol: float = ONSET_TOL_S, pitch_tol: float = PITCH_TOL_SEMITONES) -> dict:
    """Greedy onset-then-pitch matching, one-to-one. `pred_events`/`ref_events`
    are this project's {"onset","dur","hz"} event lists (ref may additionally
    carry "midi" directly, e.g. from GuitarSet annotations -- falls back to
    hz->midi conversion if not present)."""
    def _midi(ev):
        return ev["midi"] if "midi" in ev else _hz_to_midi(ev["hz"])

    unmatched_ref = list(enumerate(ref_events))
    tp = 0
    for p in sorted(pred_events, key=lambda e: e["onset"]):
        best_idx, best_dt = None, None
        p_midi = _midi(p)
        for i, (ridx, r) in enumerate(unmatched_ref):
            dt = abs(r["onset"] - p["onset"])
            if dt <= onset_tol and abs(_midi(r) - p_midi) <= pitch_tol:
                if best_dt is None or dt < best_dt:
                    best_idx, best_dt = i, dt
        if best_idx is not None:
            tp += 1
            unmatched_ref.pop(best_idx)
    n_pred, n_ref = len(pred_events), len(ref_events)
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_ref if n_ref else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"tp": tp, "n_pred": n_pred, "n_ref": n_ref,
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def run(transcriber: str, dataset: str, data_home: str | None = None, limit: int | None = None):
    """Dataset-specific manifest loading is deliberately thin here -- each
    branch converts that dataset's own ground truth into this project's event
    format, then reuses `note_f1` unmodified, so the metric itself never
    drifts between dataset sources."""
    clips = []  # list of (clip_id, audio_path, ref_events)
    if dataset == "guitarset":
        import mirdata
        data_home = data_home or os.environ.get("GUITARSET_DIR", "/workspace/guitarset")
        if not Path(data_home).exists():
            raise SystemExit(f"GuitarSet data not found at {data_home} -- set --data-home or "
                             "GUITARSET_DIR to the extracted GuitarSet directory (same env var "
                             "`eval_guitarset.py` already uses).")
        ds = mirdata.initialize("guitarset", data_home=data_home)
        track_ids = ds.track_ids
        for tid in track_ids:
            track = ds.track(tid)
            notes = track.notes_all  # NoteData combining all 6 strings, pitch_unit="midi" already
            if notes is None or notes.intervals is None or len(notes.intervals) == 0:
                continue
            ref_events = [{"onset": float(s), "dur": float(e - s), "midi": float(p)}
                          for (s, e), p in zip(notes.intervals, notes.pitches)]
            clips.append((tid, track.audio_mix_path, ref_events))
    elif dataset == "medleydb":
        import mirdata
        from musicprobe.real_music_medleydb import note_segments, _write_snippet
        data_home = data_home or os.environ.get("MEDLEYDB_DIR")
        if not data_home:
            raise SystemExit("--data-home or MEDLEYDB_DIR required for medleydb "
                             "(path to the extracted MedleyDB-Melody mirdata directory)")
        ds = mirdata.initialize("medleydb_melody", data_home=data_home)
        snip_dir = EXP_ROOT / MEDLEYDB_SNIPPET_DIR
        for tid in ds.track_ids:
            tr = ds.track(tid)
            mel = tr.melody1  # F0Data, Hz; melody1 = single predominant melodic source
            if mel is None:
                continue
            # Bound to the first MEDLEYDB_CLIP_S seconds so transcription calls stay
            # comparable in length to GuitarSet's ~30s clips (full MedleyDB tracks run
            # minutes long -- transcribing a whole song per item isn't what Tier 1's
            # battery needs, and isn't what GuitarSet's existing arm does either).
            mask = mel.times <= MEDLEYDB_CLIP_S
            if not mask.any():
                continue
            segs = note_segments(mel.times[mask], mel.frequencies[mask])
            if not segs:
                continue
            ref_events = [{"onset": float(s["start"]), "dur": float(s["end"] - s["start"]),
                          "midi": float(s["midi"])} for s in segs]
            y, sr = tr.audio
            clip_path = snip_dir / f"{tid}_0-{int(MEDLEYDB_CLIP_S)}s.wav"
            if not _write_snippet(y, sr, 0.0, MEDLEYDB_CLIP_S, clip_path):
                continue
            clips.append((tid, clip_path, ref_events))
    else:
        raise SystemExit(f"unknown --dataset {dataset!r}, expected 'guitarset' or 'medleydb'")

    if limit:
        clips = clips[:limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{transcriber}_{dataset}.json"
    per_clip = []
    for clip_id, audio_path, ref_events in clips:
        pred_events = transcribe(audio_path, transcriber)
        score = note_f1(pred_events, ref_events)
        per_clip.append({"clip_id": clip_id, **score})
        print(f"  {clip_id}: F1={score['f1']:.3f} (P={score['precision']:.3f} R={score['recall']:.3f})")

    if per_clip:
        agg = {"mean_f1": round(sum(c["f1"] for c in per_clip) / len(per_clip), 4),
               "mean_precision": round(sum(c["precision"] for c in per_clip) / len(per_clip), 4),
               "mean_recall": round(sum(c["recall"] for c in per_clip) / len(per_clip), 4),
               "n_clips": len(per_clip)}
    else:
        agg = {"mean_f1": None, "n_clips": 0}
    result = {"transcriber": transcriber, "dataset": dataset, "aggregate": agg, "per_clip": per_clip,
              "validation_clip_ids": [c["clip_id"] for c in per_clip]}
    out_path.write_text(json.dumps(result, indent=1))
    print(f"[eval_transcriber_accuracy] {transcriber}/{dataset}: mean F1 = {agg['mean_f1']} "
          f"({agg['n_clips']} clips) -> {out_path}")
    print(f"[eval_transcriber_accuracy] EXCLUDE these clip_ids from the Tier 1 derivation-depth "
          "eval set (no held-out leakage).")
    return result


def _selftest():
    """note_f1's matching logic, verified without any real transcriber or
    dataset -- the one part of this file that doesn't need pod hardware or
    real audio."""
    ref = [{"onset": 0.0, "dur": 0.5, "midi": 60}, {"onset": 0.5, "dur": 0.5, "midi": 64},
           {"onset": 1.0, "dur": 0.5, "midi": 67}]
    pred_perfect = [{"onset": 0.01, "dur": 0.5, "midi": 60}, {"onset": 0.50, "dur": 0.5, "midi": 64},
                    {"onset": 1.02, "dur": 0.5, "midi": 67}]
    s = note_f1(pred_perfect, ref)
    assert s["f1"] == 1.0, s
    print("[selftest] near-perfect prediction -> F1=1.0: OK")

    pred_one_wrong_pitch = [{"onset": 0.01, "dur": 0.5, "midi": 61},  # wrong pitch
                            {"onset": 0.50, "dur": 0.5, "midi": 64},
                            {"onset": 1.02, "dur": 0.5, "midi": 67}]
    s = note_f1(pred_one_wrong_pitch, ref)
    assert abs(s["recall"] - 2 / 3) < 1e-3 and s["tp"] == 2, s
    print("[selftest] one wrong-pitch note correctly unmatched: OK ->", s)

    pred_extra_note = pred_perfect + [{"onset": 5.0, "dur": 0.2, "midi": 72}]
    s = note_f1(pred_extra_note, ref)
    assert s["precision"] < 1.0 and s["recall"] == 1.0, s
    print("[selftest] spurious extra note lowers precision, not recall: OK ->", s)

    s_hz = note_f1([{"onset": 0.0, "dur": 0.5, "hz": 261.63}], [{"onset": 0.0, "dur": 0.5, "midi": 60}])
    assert s_hz["f1"] == 1.0, s_hz
    print("[selftest] hz->midi fallback when 'midi' key absent: OK")

    print("[selftest] ALL NOTE_F1 CHECKS PASSED (dataset loading itself is wired against real "
          "mirdata GuitarSet/MedleyDB Track attributes -- see run() -- but needs the actual "
          "data directories and a real transcriber to execute end to end)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--transcriber", choices=["mt3", "muscriptor"])
    ap.add_argument("--dataset", choices=["guitarset", "medleydb"])
    ap.add_argument("--data-home", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        if not (a.transcriber and a.dataset):
            raise SystemExit("--transcriber and --dataset required (or --selftest)")
        run(a.transcriber, a.dataset, a.data_home, a.limit)
