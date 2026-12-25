"""Tier 1 Step 1/3 (PHASE2_PLAN.md) -- real-transcriber wrappers. Runs MT3 or
MuScriptor on a clip and returns note events in this project's existing
`{"onset", "dur", "hz"}` event format (`transcription_target.py`'s format,
chosen there because pitch stays continuous Hz rather than quantized MIDI --
same reasoning applies here), plus a per-note `confidence` field the
transcribers expose and Tier 1.5's confidence-as-text fix needs.

UNVERIFIED ON HARDWARE, same status as `real_music_medleydb.py`'s MedleyDB
loader and `extract_activations.py`'s own-encoder loaders: neither MT3 nor
MuScriptor is installed on this laptop (no GPU, no checkpoints), so
`_run_mt3_inference`/`_run_muscriptor_inference` are the two adaptation
points that need filling in against the real package APIs once this runs on
the pod -- everything else (format conversion, confidence-flag text,
selftest) is written and verified now against a synthetic stand-in, so only
those two functions are untested.

  python -m musicprobe.transcribe --selftest
"""
import argparse
from pathlib import Path


def _run_mt3_inference(audio_path) -> list[dict]:
    """ADAPTATION POINT -- fill in against the real MT3 (Google/Magenta,
    ICLR 2022) inference API once installed on the pod. Must return a list of
    {"onset_s": float, "offset_s": float, "pitch_midi": int, "velocity": int}
    dicts, time-ordered. MT3 outputs a NoteSequence (note_seq library); the
    adaptation is: run inference -> note_seq.NoteSequence -> iterate
    `.notes`, reading `.start_time`, `.end_time`, `.pitch`, `.velocity`.
    MT3 does not expose a native per-note confidence score -- if none is
    available after wiring this in, fall back to a fixed placeholder
    confidence (document the fallback explicitly in the returned dicts via a
    `confidence_is_placeholder: True` flag) rather than fabricating a number;
    Tier 1.5's confidence-as-text fix needs to know which transcriber this
    is true for."""
    raise NotImplementedError(
        "MT3 not installed in this environment. On the pod: pip install the "
        "magenta/MT3 package per github.com/magenta/mt3, run inference, convert "
        "the output note_seq.NoteSequence's `.notes` into the dict shape documented "
        "above, and replace this function body.")


def _run_muscriptor_inference(audio_path) -> list[dict]:
    """ADAPTATION POINT -- fill in against MuScriptor (HF:
    MuScriptor/muscriptor-large, MT3-token output, 5s chunks, CC BY-NC 4.0)
    once installed on the pod. Must return the same note-dict shape as
    `_run_mt3_inference`. MuScriptor is a sequence model (transformers-style
    generate() over MT3 tokens), so per-note confidence CAN be derived from
    the model's own token probabilities at decode time -- capture those
    during generation (e.g. mean token logprob over the tokens that encode
    each note event) rather than defaulting to a placeholder; this is the
    real confidence signal Tier 1.5's confidence-as-text fix is built on."""
    raise NotImplementedError(
        "MuScriptor not installed in this environment. On the pod: load "
        "MuScriptor/muscriptor-large via transformers, chunk the clip into 5s "
        "windows per the model card, run generate() capturing per-token logprobs, "
        "decode MT3 tokens to notes, convert to the dict shape documented above, "
        "and replace this function body.")


def _midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def notes_to_event_format(notes: list[dict]) -> list[dict]:
    """Converts a transcriber's raw note dicts (onset_s/offset_s/pitch_midi,
    optional confidence) into this project's {"onset","dur","hz",
    "confidence"} event format, matching `transcription_target.py`'s shape
    plus the one new field Tier 1.5 needs."""
    out = []
    for n in sorted(notes, key=lambda n: n["onset_s"]):
        out.append({
            "onset": round(float(n["onset_s"]), 3),
            "dur": round(float(n["offset_s"] - n["onset_s"]), 3),
            "hz": round(_midi_to_hz(n["pitch_midi"]), 1),
            "confidence": round(float(n.get("confidence", 1.0)), 3),
            "confidence_is_placeholder": bool(n.get("confidence_is_placeholder", False)),
        })
    return out


TRANSCRIBERS = {"mt3": _run_mt3_inference, "muscriptor": _run_muscriptor_inference}


def transcribe(audio_path, transcriber: str) -> list[dict]:
    """Top-level entry point Tier 1's runner calls: audio -> validated event
    format. Raises if `transcriber` isn't one of TRANSCRIBERS -- caller
    should catch NotImplementedError here until the pod wiring lands."""
    if transcriber not in TRANSCRIBERS:
        raise ValueError(f"unknown transcriber {transcriber!r}, expected one of {list(TRANSCRIBERS)}")
    raw_notes = TRANSCRIBERS[transcriber](audio_path)
    return notes_to_event_format(raw_notes)


def confidence_flags(events: list[dict], threshold: float = 0.5) -> list[tuple[float, float]]:
    """Contiguous (start, end) spans where confidence < threshold -- the
    input to Tier 1.5's confidence-as-text fix. Adjacent low-confidence notes
    are merged into one span so the text stays short."""
    spans = []
    cur_start = None
    prev_end = None
    for ev in events:
        if ev.get("confidence", 1.0) < threshold:
            if cur_start is None:
                cur_start = ev["onset"]
            prev_end = ev["onset"] + ev["dur"]
        else:
            if cur_start is not None:
                spans.append((cur_start, prev_end))
                cur_start = None
    if cur_start is not None:
        spans.append((cur_start, prev_end))
    return spans


def confidence_text(events: list[dict], threshold: float = 0.5) -> str:
    """Plain-text confidence readout appended next to the transcript -- the
    exact channel Tier 1.5 fix step 5 (deferring to wrong transcripts ->
    confidence-as-text) surfaces to the model. Same convention as
    `f0_text.py`'s pitch-tracker readout: plain sentence, no schema."""
    spans = confidence_flags(events, threshold)
    if not spans:
        return "Transcription confidence: high throughout."
    parts = ", ".join(f"{s:.2f}-{e:.2f}s" for s, e in spans)
    return f"Transcription confidence: low in the following span(s): {parts}."


def _selftest():
    """Synthetic stand-in -- no real MT3/MuScriptor checkpoint needed.
    Verifies the format conversion and confidence-flagging logic, which is
    everything in this file that doesn't require the two ADAPTATION POINTS
    above."""
    raw_notes = [
        {"onset_s": 0.0, "offset_s": 0.5, "pitch_midi": 60, "confidence": 0.95},
        {"onset_s": 0.5, "offset_s": 1.0, "pitch_midi": 64, "confidence": 0.30},
        {"onset_s": 1.0, "offset_s": 1.5, "pitch_midi": 67, "confidence": 0.25},
        {"onset_s": 2.0, "offset_s": 2.5, "pitch_midi": 72, "confidence": 0.90},
    ]
    events = notes_to_event_format(raw_notes)
    assert len(events) == 4
    assert abs(events[0]["hz"] - 261.6) < 1.0, events[0]
    assert all("confidence" in e for e in events)
    print("[selftest] notes_to_event_format: OK ->", events[0])

    spans = confidence_flags(events, threshold=0.5)
    assert spans == [(0.5, 1.5)], f"expected one merged low-confidence span, got {spans}"
    print("[selftest] confidence_flags merges adjacent low-confidence notes: OK ->", spans)

    txt = confidence_text(events, threshold=0.5)
    assert "0.50-1.50s" in txt, txt
    print("[selftest] confidence_text:", txt)

    high_conf_events = notes_to_event_format(
        [{"onset_s": 0.0, "offset_s": 0.5, "pitch_midi": 60, "confidence": 0.99}])
    assert confidence_text(high_conf_events) == "Transcription confidence: high throughout."
    print("[selftest] confidence_text with no low-confidence spans: OK")

    try:
        transcribe(Path("dummy.wav"), "mt3")
        raise AssertionError("expected NotImplementedError before pod wiring lands")
    except NotImplementedError:
        print("[selftest] transcribe('mt3') correctly raises NotImplementedError (not yet wired on this machine)")

    print("[selftest] ALL TRANSCRIBE.PY CHECKS PASSED (format/confidence logic only -- "
          "MT3/MuScriptor inference itself needs pod hardware, see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
