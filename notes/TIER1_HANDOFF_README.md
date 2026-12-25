# Tier 1 handoff — real-transcriber derivation ladder

Scoped handoff for Sethuraman to start running Phase 2 / Tier 1: the Western
real-transcriber derivation ladder from `PHASE2_PLAN.md`. Full context in
`PHASE2_PLAN.md` (Tier 1 section) and `TIER1_BUILD_SPEC.md` (the step-by-step
spec this code implements) — this doc is just setup + what's left.

## What's built

Nine new modules plus the two planning docs, covering every pure/testable
step of the pipeline. Each one's logic is unit-tested via `--selftest`
against synthetic fixtures (no GPU or data needed) and passes.

```
experiments/
  musicprobe/
    transcribe.py              transcription wrapper + note-event format;
                                converts MT3/MuScriptor output into
                                {onset, dur, hz, confidence} triples
    transcription_target.py    the note-event format itself (reused by
                                everything downstream)
    real_music_medleydb.py     MedleyDB melody-F0 loader (synthetic stand-in
                                tested; real data needs Zenodo access — see below)
  gpu/
    eval_tier1_realtranscriber.py   the 7-condition battery runner:
                                audio / oracle / mt3 / muscriptor /
                                audio+transcript / mismatched / corrupted d0-d3
    eval_transcriber_accuracy.py    note-level F1 scorer (greedy onset+pitch
                                matching) — validates a transcript against
                                ground truth before trusting it as a condition
    transcript_corruption.py   injects a transcript edit that forces a
                                specific wrong verdict, at 4 depths
    logit_lens.py              suppressed-vs-absent mechanism classifier;
                                builds on logit_lens_ladder.py's existing
                                hardware-verified model loading (Qwen +
                                AF3) rather than re-deriving it
    fix_activation_steering.py steering-vector fix for the "suppressed"
                                case (mean(correct) − mean(deferred))
  analysis/
    transcriber_extractors.py  structure/modulation verdict extraction
                                from real transcript note events (the
                                transcript-input equivalent of
                                mir_extractors.py's synthetic-input version)
notes/
  PHASE2_PLAN.md               full Phase 2 plan (4 questions, 5 tiers,
                                locked datasets table)
  TIER1_BUILD_SPEC.md          the spec this code implements, step by step
```

## Pipeline at a glance

```
real audio clip
  -> transcribe() [MT3 or MuScriptor]  -> note events (onset, dur, hz, confidence)
  -> transcriber_extractors.py          -> structure/modulation verdict + fields
  -> transcript_corruption.py (optional) -> deliberately wrong verdict, depth 0-3
  -> eval_tier1_realtranscriber.py       -> builds all 7 conditions, prompts the model
  -> logit_lens.py                       -> on a wrong answer, classify suppressed vs absent
  -> fix_activation_steering.py          -> if suppressed, try steering it back
```

## Quickstart — selftests only, no GPU or data required

```bash
cd experiments
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas librosa soundfile

for f in musicprobe/transcribe.py musicprobe/transcription_target.py \
         musicprobe/real_music_medleydb.py \
         gpu/eval_tier1_realtranscriber.py gpu/eval_transcriber_accuracy.py \
         gpu/transcript_corruption.py gpu/logit_lens.py \
         gpu/fix_activation_steering.py analysis/transcriber_extractors.py; do
  echo "=== $f ==="
  python "$f" --selftest
done
```

All nine should print a pass. This is the right place to start — it confirms
the logic is sound before spending any GPU time.

## Hardware you'll need

**GPU.** Tier 1 loads the same two open models already used for the ICASSP
paper — `Qwen/Qwen2.5-Omni-7B` and `nvidia/audio-flamingo-3-hf` (AF3), both
in bf16 via `device_map="auto"`. On the project's existing shared box
(`notes/GPU_RULES.md`, A100 server) a single A100 already comfortably runs
both of these plus a 30B-parameter MoE model at bf16 — so **one A100 (80GB
preferred; 40GB is tight but workable for just these two models) is enough**.
If you're spinning up your own pod rather than sharing that box, a single
A100-80GB or H100-80GB instance is the right spec — no multi-GPU needed for
this tier.

**Disk.** Budget ~100GB: Qwen2.5-Omni-7B and AF3 weights (~15-20GB each in
bf16), MT3 and MuScriptor checkpoints (MuScriptor is ~1.3B params, a few GB;
MT3 is small), plus GuitarSet/MedleyDB audio once wired in.

**Software.**
```bash
pip install torch transformers==5.17.0 accelerate librosa soundfile numpy pandas
```
`transformers==5.17.0` is pinned deliberately — it's the version already
confirmed (via the ICASSP/rebuttal work) to support both
`Qwen2_5OmniForConditionalGeneration` and `AudioFlamingo3ForConditionalGeneration`
natively. An older transformers will not have the AF3 model class.

Optional, only needed for the two NotImplementedError adaptation points below:
- `note_seq` — if you wire up real MT3 inference (outputs a `NoteSequence`)
- `GOOGLE_API_KEY` env var — only for the Gemini depth-3 condition
  (`--gemini-depth3` flag on `eval_tier1_realtranscriber.py`); open models
  stop at depth 2 since they already floor out there per the ICASSP results

**If you're on the shared A100 box**, follow `notes/GPU_RULES.md` exactly —
check `nvidia-smi` ownership before touching a GPU, cap CPU threads, clean up
after every job. If you get your own dedicated pod instead, none of that
applies; just make sure it's a single 80GB-class card as above.

## What's NOT wired up yet (by design, not oversight)

Three genuine hardware/data adaptation points are left as explicit
`NotImplementedError`s with the exact wiring instructions written into each
docstring — they need real inference or real datasets, and faking them would
invalidate the perception-vs-reasoning split this whole tier is built to
test:

1. **`musicprobe/transcribe.py`** — `_run_mt3_inference` /
   `_run_muscriptor_inference`. Needs real MT3 (TensorFlow/JAX, outputs
   `note_seq.NoteSequence`) and MuScriptor (HuggingFace `transformers`,
   `.generate()` with per-token logprobs for confidence) inference wired in.
2. **`gpu/eval_transcriber_accuracy.py`** — `run()`'s GuitarSet/MedleyDB
   dataset-loading branches. GuitarSet is already cleared and in this repo;
   MedleyDB needs Zenodo access (see `PHASE2_PLAN.md`'s locked-datasets
   table — Rupali has a per-researcher grant already, you'll need your own
   separate request).
3. **`gpu/eval_tier1_realtranscriber.py`**'s `load_items()` — oracle
   ground-truth note events, per dataset.

Everything else (condition building, corruption, extraction, F1 matching,
mechanism classification, steering math) is fully implemented and tested.

## Where this lives

Branch `phase2-tier1-build`, pushed to `rupalirajesh/tool_augmented_music_understanding`.
A PR against this repo's `rebuttal-experiments` branch is queued but not yet
opened — ping Rupali if you don't see it yet.
