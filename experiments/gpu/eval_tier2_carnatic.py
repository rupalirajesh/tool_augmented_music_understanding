"""Tier 2 (PHASE2_PLAN.md) -- the Carnatic depth-ladder battery runner, for
all three tests (raga ID, gamaka type/convention, tala graded pair). Same
resume-safe, per-item-JSON pattern as Tier 1's `eval_tier1_realtranscriber.py`
and `eval_format_sweep_realtool.py` before it.

  python eval_tier2_carnatic.py --test raga_id --model qwen \\
      --ragas Kalyani,Shankarabharanam --data-home /path/to/saraga
  python eval_tier2_carnatic.py --test gamaka --model qwen \\
      --gamaka-items /path/to/filled_in_items.yaml
  python eval_tier2_carnatic.py --test tala --model qwen --data-home /path/to/saraga

REAL WIRING, UNEXECUTED: needs Saraga audio (raga_id, tala) or hand-authored
gamaka items (gamaka), plus compIAM, none present on this machine. The
prompt-building and resume-safe bookkeeping below is dataset-independent and
exercised by --selftest.
"""
import argparse
import json
import sys
import time
from pathlib import Path

GPU = Path(__file__).resolve().parent
EXP = GPU.parent
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(EXP))
sys.path.insert(0, str(EXP / "scripts"))
from musicprobe.config import RESULTS_ROOT  # noqa: E402
from eval_format_sweep import load_gen  # noqa: E402
import generate_tier2_raga_id  # noqa: E402 (no heavy deps at module scope; just the table)

OUT = RESULTS_ROOT / "tier2_carnatic"


def build_prompt(question: str, prompt_extra: str | None, with_audio: bool) -> str:
    if prompt_extra is None:
        lead = "" if with_audio else "No tool report is available for this clip.\n"
        return f"{lead}{question}" if lead else question
    lead = ("Evidence from an automatic analysis tool is given below. Use it.\n" if not with_audio else
            "You are given the audio and evidence from an automatic analysis tool.\n")
    return f"{lead}\n{prompt_extra}\n\n{question}"


def _tag(model: str) -> str:
    return {"qwen": "base_model"}.get(model, model.replace("gemini-", "gemini").replace(".", "").replace("-", ""))


def run_conditions(target: Path, meta: dict, conds: dict[str, dict], question: str | dict[str, str],
                   gen, audio_base: Path | None) -> int:
    """Resume-safe: writes/updates one JSON file per item, skipping
    conditions already recorded there. Returns the number of NEW generations
    run. `audio_base` resolves a condition's audio path when with_audio=True
    and the item carries a relative `audio_path`; pass None if `meta`
    already carries an absolute path. `question` is either one string shared
    by every condition, or a {condition_name: question} dict for items whose
    question itself changes with depth (gamaka's d2 adds "...and is it
    conventional?", which d0/d1 don't ask)."""
    rec = json.loads(target.read_text()) if target.exists() else {**meta, "results": []}
    done = {r["condition"] for r in rec["results"]}
    n = 0
    for cond_name, cfg in conds.items():
        if cond_name in done:
            continue
        q = question[cond_name] if isinstance(question, dict) else question
        prompt = build_prompt(q, cfg["prompt_extra"], cfg["with_audio"])
        audio = None
        if cfg["with_audio"]:
            audio_path = meta.get("audio_path")
            audio = (audio_base / audio_path) if (audio_base and audio_path) else audio_path
        t0 = time.time()
        try:
            resp = gen(prompt, audio)
        except Exception as e:
            resp = f"[GEN ERROR: {e!r}]"
        rec["results"].append({"condition": cond_name, "with_audio": cfg["with_audio"],
                               "prompt": prompt, "raw_response": resp,
                               "elapsed_s": round(time.time() - t0, 2)})
        n += 1
    target.write_text(json.dumps(rec, indent=1))
    return n


def run_raga_id(model: str, data_home: str | None, ragas: list[str], smoke: bool = False) -> int:
    gr = generate_tier2_raga_id
    gen = load_gen(model)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = _tag(model)
    n = 0
    for raga in (ragas[:1] if smoke else ragas):
        item_id = f"ragaid_{raga.lower().replace(' ', '_')}"
        item = gr.build_item(item_id, raga, data_home=data_home)
        if item is None:
            continue
        conds = gr.build_conditions(item)
        target = OUT / f"ragaid_{item_id}_{tag}.json"
        n += run_conditions(target, {"item_id": item_id, "phenom": "raga_id", "model": model,
                                     "tag": tag, "ground_truth": item["ground_truth"],
                                     "audio_path": item["audio_path"]},
                           conds, gr.QUESTION, gen, audio_base=None)
    return n


def run_gamaka(model: str, items_yaml: Path, data_home: str | None, smoke: bool = False) -> int:
    """`_validate_item`'s warnings are sanity checks, not hard failures (per
    its own docstring: an off-vocabulary gamaka_type can be a deliberate
    taxonomy choice) -- print them, but only skip an item for the fields
    that would actually break `build_item_conditions` (empty required field,
    or a real build-time error such as a missing tonic_hz)."""
    import yaml
    import generate_tier2_gamaka as gg
    items = yaml.safe_load(items_yaml.read_text())["items"]
    gen = load_gen(model)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = _tag(model)
    n = 0
    for item in (items[:1] if smoke else items):
        for w in gg._validate_item(item):
            print(f"[run_gamaka] WARNING: {w}")
        if not item.get("gamaka_type") or not item.get("raga") or not item.get("audio_path"):
            print(f"[run_gamaka] skipping {item.get('item_id')!r}: required field(s) empty")
            continue
        try:
            conds = gg.build_item_conditions(item, data_home=data_home)
        except Exception as e:
            print(f"[run_gamaka] skipping {item.get('item_id')!r}: {e!r}")
            continue
        # d2 adds "...and is it conventional?" to the question itself, not just the report
        questions = {name: (gg.QUESTION_CONVENTIONAL if name == "d2" else gg.QUESTION_TYPE)
                    for name in conds}
        target = OUT / f"gamaka_{item['item_id']}_{tag}.json"
        n += run_conditions(target, {"item_id": item["item_id"], "phenom": "gamaka", "model": model,
                                     "tag": tag, "ground_truth": item["gamaka_type"],
                                     "audio_path": item["audio_path"]},
                           conds, questions, gen, audio_base=None)
    return n


def run_tala(model: str, data_home: str | None, smoke: bool = False) -> int:
    import generate_tier2_tala as gt
    from musicprobe.saraga_loader import SaragaDataset
    ds = SaragaDataset(data_home=data_home)
    gen = load_gen(model)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = _tag(model)
    n = 0
    track_ids = ds.track_ids()
    for tid in (track_ids[:1] if smoke else track_ids):
        track = ds.track(tid)
        try:
            tala = ds.tala_name(track)
        except KeyError:
            continue
        if tala is None:
            continue
        pallavi_win, kalpana_win = gt.select_section_pair(ds, track)
        if pallavi_win is None or kalpana_win is None:
            continue
        for section_name, window in (("pallavi", pallavi_win), ("kalpana_swaram", kalpana_win)):
            start, end = window
            oracle_onsets = gt.oracle_onsets_in_window(track, start, end)
            conds = {
                "audio": {"prompt_extra": None, "with_audio": True},
                "d0": {"prompt_extra": gt.format_d0_report(tala), "with_audio": False},
                "d1_oracle": {"prompt_extra": gt.format_d1_report(oracle_onsets), "with_audio": False},
            }
            # real-tool arm (mirrors Tier 1's oracle/real-tool split, per this
            # module's own docstring) -- needs compIAM; omitted, not faked,
            # when it's unavailable.
            try:
                tool_onsets = gt.tool_onsets_in_window(track.audio_path, start, end, data_home=data_home)
                conds["d1_tool"] = {"prompt_extra": gt.format_d1_report(tool_onsets), "with_audio": False}
            except Exception as e:
                print(f"[run_tala] tool onset arm unavailable for {tid}/{section_name}: {e!r}")
            item_id = f"tala_{tid}_{section_name}"
            target = OUT / f"{item_id}_{tag}.json"
            n += run_conditions(target, {"item_id": item_id, "phenom": "tala", "model": model,
                                         "tag": tag, "ground_truth": tala,
                                         "audio_path": str(track.audio_path), "section": window},
                               conds, gt.QUESTION, gen, audio_base=None)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=["raga_id", "gamaka", "tala"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-home", default=None, help="Saraga Carnatic mirdata data_home")
    ap.add_argument("--ragas", default=",".join(r[3] for r in generate_tier2_raga_id.RAGA_MODE_TABLE),
        help="comma-separated raga names for --test raga_id (default: all of RAGA_MODE_TABLE)")
    ap.add_argument("--gamaka-items", type=Path, help="filled-in YAML for --test gamaka")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.test == "raga_id":
        ragas = [r.strip() for r in a.ragas.split(",") if r.strip()]
        n = run_raga_id(a.model, a.data_home, ragas, a.smoke)
    elif a.test == "gamaka":
        if not a.gamaka_items:
            raise SystemExit("--gamaka-items is required for --test gamaka (a filled-in copy of "
                             "the template from generate_tier2_gamaka.py --write-template)")
        n = run_gamaka(a.model, a.gamaka_items, a.data_home, a.smoke)
    else:
        n = run_tala(a.model, a.data_home, a.smoke)
    print(f"done: {n} new generations -> {OUT}", flush=True)


def _selftest():
    """build_prompt + run_conditions' resume-safe bookkeeping, with a fake
    `gen` callable -- no real model, audio, or Saraga/compIAM needed."""
    import tempfile

    p_audio_only = build_prompt("What raga is this?", None, with_audio=True)
    assert p_audio_only == "What raga is this?"
    p_with_report = build_prompt("What raga is this?", "tonic: 220 Hz", with_audio=False)
    assert "tonic: 220 Hz" in p_with_report and "Evidence from an automatic analysis tool" in p_with_report
    print("[selftest] build_prompt formatting: OK")

    calls = []

    def fake_gen(prompt, audio):
        calls.append((prompt, audio))
        return f"response to: {prompt[:20]}"

    conds = {"audio": {"prompt_extra": None, "with_audio": True},
             "d0": {"prompt_extra": "raga: Kalyani", "with_audio": False}}
    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "item.json"
        n1 = run_conditions(target, {"item_id": "x", "audio_path": "clip.wav"}, conds,
                            "What raga?", fake_gen, audio_base=Path("/base"))
        assert n1 == 2, n1
        assert calls[0][1] == Path("/base/clip.wav")  # with_audio resolved against audio_base
        assert calls[1][1] is None
        print("[selftest] run_conditions: first pass runs both conditions, resolves audio path: OK")

        n2 = run_conditions(target, {"item_id": "x", "audio_path": "clip.wav"}, conds,
                            "What raga?", fake_gen, audio_base=Path("/base"))
        assert n2 == 0, "resume-safe: already-recorded conditions must not re-run"
        print("[selftest] run_conditions: second pass is a no-op (resume-safe): OK")

        rec = json.loads(target.read_text())
        assert len(rec["results"]) == 2
        print("[selftest] on-disk record has both results, no duplicates: OK")

    print("[selftest] ALL EVAL_TIER2_CARNATIC CHECKS PASSED (run_raga_id/run_gamaka/run_tala "
          "themselves need real Saraga audio + compIAM, or hand-authored gamaka items -- "
          "see module docstring)")


if __name__ == "__main__":
    ap2 = argparse.ArgumentParser(add_help=False)
    ap2.add_argument("--selftest", action="store_true")
    known, _ = ap2.parse_known_args()
    if known.selftest:
        _selftest()
    else:
        main()
