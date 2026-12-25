"""Tier 1 Step 2/3 (PHASE2_PLAN.md) -- the real-transcriber derivation-depth
battery. Same resume-safe, per-item-JSON pattern as `eval_format_sweep_realtool.py`,
extended to the 7 conditions the plan calls for instead of a 6-format x 2-audio
sweep of the SAME true fact:

  audio                 audio only, no report (baseline)
  oracle                ground-truth notation as text, no audio (upper bound)
  mt3 / muscriptor      a real transcript, as text, no audio
  audio_mt3 / audio_muscriptor   audio + that transcript, together
  mismatched_mt3 / mismatched_muscriptor   a DIFFERENT clip's transcript,
                        paired with THIS clip's audio and THIS clip's question
                        (tests whether the model checks the report against the
                        audio at all)
  corrupted_d0..d3      a deliberately corrupted transcript (see
                        transcript_corruption.py), depths 0-2 for every model,
                        depth 3 added for Gemini only (open models already
                        floor out by depth 2 per the ICASSP results)

Each item needs: this clip's audio path, this clip's duration, this clip's
TRUE note events (for the oracle/mt3/muscriptor/corrupted conditions) and
ground truth. Sourcing true note events differs by dataset (synthetic battery
has ground-truth MIDI for free; GuitarSet/MedleyDB need their own annotation
format converted) -- `ItemSource` below is the one adaptation seam; the
condition-building logic beneath it is dataset-agnostic and unit-tested
against synthetic note events (see --selftest).

  python eval_tier1_realtranscriber.py --model qwen --phenom structure,modulation --gemini-depth3
"""
import argparse
import fnmatch
import glob
import json
import sys
import time
from pathlib import Path
from dataclasses import dataclass

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "analysis"))
sys.path.insert(0, str(EXP / "scripts"))
from musicprobe.config import RESULTS_ROOT, EXP_ROOT  # noqa: E402
from eval_format_sweep import QUESTION, load_gen  # noqa: E402
from eval_format_sweep_realtool import _fmt_structure, _fmt_modulation  # noqa: E402
from transcript_corruption import corrupted_report_at_depth  # noqa: E402
from musicprobe.transcribe import transcribe, confidence_text  # noqa: E402
import transcriber_extractors as tx  # noqa: E402

OUT = RESULTS_ROOT / "tier1_realtranscriber"
# What transcribe() raises when a transcriber isn't usable on this machine
# (missing checkpoint/env var -> RuntimeError; missing package -> Import/
# ModuleNotFoundError; bad gin/checkpoint path -> OSError/FileNotFoundError;
# pre-wiring NotImplementedError kept for backward compatibility). Caught
# here so one missing transcriber degrades gracefully instead of crashing
# the whole battery -- never caught to paper over a real bug in a transcriber
# that IS available, only genuine unavailability.
TRANSCRIBER_UNAVAILABLE = (NotImplementedError, RuntimeError, ImportError,
                          ModuleNotFoundError, OSError, FileNotFoundError)
FMT = {"structure": _fmt_structure, "modulation": _fmt_modulation}
EXTRACT = {"structure": tx.extract_structure, "modulation": tx.extract_modulation}
WRONG_TARGET = {
    # the value handed to transcript_corruption's CORRUPT[phenom] to force the
    # OPPOSITE of a given true verdict -- phenom-specific since structure's
    # axis is a bool (returns) and modulation's is a string (mode)
    "structure": lambda true_returns: not true_returns,
    "modulation": lambda true_mode: "minor" if true_mode == "major" else "major",
}


@dataclass
class Tier1Item:
    """One clip's worth of inputs. `oracle_events` is this clip's TRUE note
    events (ground-truth MIDI for the synthetic battery, hand annotations for
    GuitarSet/MedleyDB) -- never a transcriber's output. `duration` in seconds."""
    item_id: str
    phenom: str
    audio_path: str
    duration: float
    oracle_events: list[dict]
    ground_truth: str


def _item_notes_fn(phenom: str):
    """Returns the matching generator's item_notes(transpose, variant) ->
    (notes_a, notes_b), the pure (no audio re-render) ground-truth note
    computation added alongside this file specifically for Tier 1."""
    if phenom == "structure":
        import generate_suite_c_structure as _g
    elif phenom == "modulation":
        import generate_suite_c_modulation as _g
    else:
        raise ValueError(f"no item_notes() generator wired for phenom {phenom!r} -- "
                         "Tier 1's scope is structure and modulation only (PHASE2_PLAN.md "
                         "Step 6), matching the ICASSP paper's two mechanism cases.")
    return _g.item_notes


def load_items(phenom: str, pattern: str = "*") -> list[Tier1Item]:
    """Real ground truth, sourced from the existing `results/suite_c/
    {phenom}_*.json` manifests -- the same per-item-per-model-tag files the
    ICASSP paper's own eval already produced and scored. Each file holds one
    `item` dict (item_id/transpose/variant/audio_a/audio_b/ground_truth_a/
    ground_truth_b); many files share the same item (one per model tag), so
    this dedups by item_id after reading the `item` dict itself, not the
    filename (item_ids can contain underscores, filenames can't be split
    unambiguously).

    `oracle_events` -- the TRUE note events, never a transcriber's guess --
    comes from `generate_suite_c_{structure,modulation}.item_notes()`,
    re-deriving the exact MIDI used to render that item's audio from its
    (transpose, variant) pair rather than re-running fluidsynth (deterministic,
    so this always matches the already-rendered .wav on disk; verified by
    those generators' own --selftest, which checks transpose=0/variant=0
    reproduces the original, already-reviewed item exactly).

    Each base item yields TWO Tier1Items (`{item_id}_a`, `{item_id}_b`) --
    the counterfactual pair the paper's paired statistics (McNemar) compare,
    functioning as independent test cases here since each has its own
    ground truth. `pattern` is an fnmatch filter against item_id (default:
    everything found)."""
    import soundfile as sf
    note_fn = _item_notes_fn(phenom)
    manifest_dir = RESULTS_ROOT / "suite_c"
    seen: dict[str, dict] = {}
    for path in sorted(manifest_dir.glob(f"{phenom}_*.json")):
        try:
            rec = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        item = rec.get("item") if isinstance(rec, dict) else None
        if not item or "item_id" not in item or item["item_id"] in seen:
            continue
        if not fnmatch.fnmatch(item["item_id"], pattern):
            continue
        seen[item["item_id"]] = item

    items: list[Tier1Item] = []
    for item_id, item in sorted(seen.items()):
        if "transpose" not in item or "variant" not in item:
            print(f"[load_items] skipping {item_id!r}: manifest has no transpose/variant "
                  "to regenerate ground truth from")
            continue
        try:
            notes_a, notes_b = note_fn(transpose=item["transpose"], variant=item["variant"])
        except (IndexError, KeyError, ValueError) as e:
            print(f"[load_items] skipping {item_id!r}: can't regenerate ground-truth notes ({e})")
            continue
        for suffix, notes, audio_key, gt_key in (
            ("a", notes_a, "audio_a", "ground_truth_a"),
            ("b", notes_b, "audio_b", "ground_truth_b"),
        ):
            audio_rel = item.get(audio_key)
            gt = item.get(gt_key)
            if not audio_rel or gt is None:
                continue
            audio_abs = EXP_ROOT / audio_rel
            if not audio_abs.exists():
                print(f"[load_items] skipping {item_id}_{suffix}: audio not found at {audio_abs} "
                      "-- regenerate it with the matching generate_suite_c_*.py script first")
                continue
            duration = float(sf.info(str(audio_abs)).duration)
            items.append(Tier1Item(item_id=f"{item_id}_{suffix}", phenom=phenom,
                                   audio_path=audio_rel, duration=duration,
                                   oracle_events=notes, ground_truth=gt))
    return items


def build_conditions(phenom: str, item: Tier1Item, other_item: Tier1Item | None,
                     transcribers: tuple[str, ...], gemini_depth3: bool) -> dict[str, dict]:
    """Returns {condition_name: {"prompt_extra": str|None, "with_audio": bool,
    "depth": int|None}}. `prompt_extra` is the report text to prepend, or None
    for audio-only. `other_item`'s transcript supplies the mismatched
    conditions; pass None to skip them (e.g. when only one item is available)."""
    oracle_fields, oracle_verdict, oracle_meta = EXTRACT[phenom](item.oracle_events, item.duration)
    true_axis = oracle_meta["returns"] if phenom == "structure" else oracle_meta["new_mode"]
    wrong_target = WRONG_TARGET[phenom](true_axis)

    conds = {"audio": {"prompt_extra": None, "with_audio": True, "depth": None}}
    conds["oracle"] = {"prompt_extra": FMT[phenom](oracle_fields, oracle_verdict)["F4_multifact_report"],
                       "with_audio": False, "depth": None}

    transcript_fields = {}
    for name in transcribers:
        try:
            events = transcribe(EXP_ROOT / item.audio_path, name)
        except TRANSCRIBER_UNAVAILABLE:
            continue  # transcriber not wired/available on this machine -- skip, don't fake it
        fields, verdict, meta = EXTRACT[phenom](events, item.duration)
        transcript_fields[name] = (fields, verdict, events)
        report = FMT[phenom](fields, verdict)["F4_multifact_report"]
        conds[name] = {"prompt_extra": report, "with_audio": False, "depth": None}
        conds[f"audio_{name}"] = {"prompt_extra": report, "with_audio": True, "depth": None}
        conds[f"audio_{name}_confidence"] = {
            "prompt_extra": report + "\n" + confidence_text(events),
            "with_audio": True, "depth": None}

        if other_item is not None:
            try:
                other_events = transcribe(EXP_ROOT / other_item.audio_path, name)
                other_fields, other_verdict, _ = EXTRACT[phenom](other_events, other_item.duration)
                mismatched_report = FMT[phenom](other_fields, other_verdict)["F4_multifact_report"]
                conds[f"mismatched_{name}"] = {"prompt_extra": mismatched_report,
                                               "with_audio": True, "depth": None}
            except TRANSCRIBER_UNAVAILABLE:
                pass

        depths = (0, 1, 2, 3) if gemini_depth3 else (0, 1, 2)
        for d in depths:
            res = corrupted_report_at_depth(phenom, events, item.duration, wrong_target, d)
            conds[f"corrupted_{name}_d{d}"] = {"prompt_extra": res["report_text"],
                                               "with_audio": False, "depth": d,
                                               "wrong_target": wrong_target}
    return conds


def build_prompt(phenom: str, prompt_extra: str | None, with_audio: bool) -> str:
    if prompt_extra is None:
        lead = "" if with_audio else "No tool report is available for this clip.\n"
        return f"{lead}{QUESTION[phenom]}" if lead else QUESTION[phenom]
    lead = ("Evidence from an automatic analysis tool is given below. Use it.\n" if not with_audio else
            "You are given the audio and evidence from an automatic analysis tool.\n")
    return f"{lead}\n{prompt_extra}\n\n{QUESTION[phenom]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--phenom", default="structure,modulation")
    ap.add_argument("--transcribers", default="mt3,muscriptor")
    ap.add_argument("--gemini-depth3", action="store_true",
                    help="add depth-3 corrupted conditions (Gemini only, per the plan)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    PHENOMENA = tuple(p.strip() for p in a.phenom.split(",") if p.strip())
    transcribers = tuple(t.strip() for t in a.transcribers.split(",") if t.strip())
    tag = {"qwen": "base_model"}.get(a.model, a.model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))
    OUT.mkdir(parents=True, exist_ok=True)

    gen = load_gen(a.model)
    n = 0
    for phenom in PHENOMENA:
        items = load_items(phenom, "*")
        if a.smoke:
            items = items[:2]
        for i, item in enumerate(items):
            other = items[(i + 1) % len(items)] if len(items) > 1 else None
            conds = build_conditions(phenom, item, other, transcribers, a.gemini_depth3)
            target = OUT / f"{phenom}_{item.item_id}_{tag}.json"
            rec = json.loads(target.read_text()) if target.exists() else {
                "item_id": item.item_id, "phenom": phenom, "model": a.model, "tag": tag,
                "ground_truth": item.ground_truth, "results": []}
            done = {r["condition"] for r in rec["results"]}
            for cond_name, cfg in conds.items():
                if cond_name in done:
                    continue
                prompt = build_prompt(phenom, cfg["prompt_extra"], cfg["with_audio"])
                audio = EXP_ROOT / item.audio_path if cfg["with_audio"] else None
                t0 = time.time()
                try:
                    resp = gen(prompt, audio)
                except Exception as e:
                    resp = f"[GEN ERROR: {e!r}]"
                rec["results"].append({"condition": cond_name, "with_audio": cfg["with_audio"],
                                       "depth": cfg["depth"], "prompt": prompt,
                                       "raw_response": resp, "elapsed_s": round(time.time() - t0, 2)})
                n += 1
            target.write_text(json.dumps(rec, indent=1))
    print(f"done: {n} new generations -> {OUT}", flush=True)


def _selftest():
    """build_conditions + build_prompt logic only -- no transcriber, no audio,
    no model call. Uses synthetic note events, same fixtures as
    transcript_corruption.py's selftest."""
    import numpy as np
    dur = 12.0
    notes_abc = (
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(0, 4) for hz in (261.63, 329.63, 392.00)] +
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(4, 8) for hz in (329.63, 415.30, 493.88)] +
        [{"onset": float(t), "dur": 1.0, "hz": hz} for t in range(8, 12) for hz in (293.66, 369.99, 440.00)]
    )
    item = Tier1Item(item_id="selftest_struct", phenom="structure", audio_path="fake.wav",
                     duration=dur, oracle_events=notes_abc, ground_truth="through-composed")

    # monkeypatch this module's `transcribe` name so build_conditions can run
    # without a real transcriber -- the point of this test is the condition-
    # building logic, not transcription itself.
    orig = globals()["transcribe"]
    globals()["transcribe"] = lambda audio_path, name: notes_abc
    try:
        conds = build_conditions("structure", item, None, ("mt3",), gemini_depth3=True)
    finally:
        globals()["transcribe"] = orig

    expected = {"audio", "oracle", "mt3", "audio_mt3", "audio_mt3_confidence",
                "corrupted_mt3_d0", "corrupted_mt3_d1", "corrupted_mt3_d2", "corrupted_mt3_d3"}
    assert expected.issubset(conds.keys()), f"missing conditions: {expected - conds.keys()}"
    print(f"[selftest] build_conditions produced {len(conds)} conditions, all expected names present: OK")

    assert conds["audio"]["prompt_extra"] is None and conds["audio"]["with_audio"]
    assert conds["oracle"]["with_audio"] is False
    assert "structure_report" in conds["oracle"]["prompt_extra"]
    assert conds["corrupted_mt3_d0"]["with_audio"] is False
    print("[selftest] condition audio-flags and report content look right: OK")

    p_audio_only = build_prompt("structure", None, with_audio=True)
    assert "QUESTION" not in p_audio_only and QUESTION["structure"] in p_audio_only
    p_with_report = build_prompt("structure", "structure_report: a=1", with_audio=False)
    assert "structure_report: a=1" in p_with_report and "Evidence from an automatic analysis tool" in p_with_report
    print("[selftest] build_prompt formatting: OK")
    print("[selftest] ALL TIER1 RUNNER LOGIC CHECKS PASSED (load_items/transcribe themselves need "
          "real datasets + pod hardware)")


if __name__ == "__main__":
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--selftest", action="store_true")
    known, _ = ap2.parse_known_args()
    if known.selftest:
        _selftest()
    else:
        main()
