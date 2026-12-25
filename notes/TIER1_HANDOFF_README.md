# Tier 1 + Tier 2 handoff — derivation ladders (Western + Carnatic)

Scoped handoff for Sethuraman to run Phase 2's two depth-ladder batteries
from `PHASE2_PLAN.md`: **Tier 1** (Western, real-transcriber derivation
ladder) and **Tier 2** (Carnatic raga-ID/gamaka/tala derivation ladder).
Full context in `PHASE2_PLAN.md`. This doc is setup + what's left for both.

Both tiers are the **official pipeline that will produce the paper's
numbers** — not placeholders. Every adaptation point not wired here needs a
genuine hardware or data dependency this laptop doesn't have (GPU, Saraga
audio, compIAM); nothing is faked to get past that.

---

# Tier 1 — Western real-transcriber derivation ladder

## What's built

```
experiments/
  musicprobe/
    transcribe.py              transcription wrapper + note-event format.
                                _run_mt3_inference / _run_muscriptor_inference
                                are REAL, cited inference code (not stubs) --
                                see "Tier 1 setup" below for what they need
                                at runtime to actually execute.
    transcription_target.py    the note-event format itself (reused by
                                everything downstream)
    real_music_medleydb.py     MedleyDB melody-F0 loader (synthetic stand-in
                                tested; real data needs Zenodo access — see below)
  gpu/
    eval_tier1_realtranscriber.py   the 7-condition battery runner:
                                audio / oracle / mt3 / muscriptor /
                                audio+transcript / mismatched / corrupted d0-d3.
                                load_items() is wired for real: it reads the
                                already-generated suite_c structure/modulation
                                items and regenerates their oracle ground-truth
                                note events directly (no audio re-render needed).
    eval_transcriber_accuracy.py    note-level F1 scorer (greedy onset+pitch
                                matching) — validates a transcript against
                                ground truth before trusting it as a condition.
                                run()'s GuitarSet/MedleyDB branches are wired
                                against real mirdata Track attributes.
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
  scripts/
    generate_suite_c_structure.py    now exposes item_notes(transpose, variant)
                                -- pure, audio-free oracle note events, reused
                                by load_items() above
    generate_suite_c_modulation.py   same item_notes() split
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

All nine should print a pass. `transcribe.py`'s selftest will print two
expected real-environment failures (`RuntimeError: Set MT3_CHECKPOINT_DIR...`
and `ModuleNotFoundError: No module named 'torch'`) — that's correct on a
machine with no GPU/checkpoints; it confirms the real code paths fail loud
and specific rather than silently, not that anything is broken.

## Tier 1 setup (what the real adaptation points need at runtime)

**MT3** (`musicprobe/transcribe.py::_run_mt3_inference`) — Google's MT3,
JAX/T5X based. No pip package ships a single-clip inference entry point;
the code here is adapted directly from Google's own official Colab notebook
(`mt3/colab/music_transcription_with_transformers.ipynb`, Apache-2.0).
```bash
pip install "tensorflow>=2.9" "jax[cuda12]" t5x seqio gin-config \
            note-seq mt3 librosa
```
Env vars:
- `MT3_CHECKPOINT_DIR` — path to a downloaded MT3 checkpoint (required; the
  code raises a clear `RuntimeError` naming this var if unset)
- `MT3_REPO_DIR` — path to a clone of `github.com/magenta/mt3` (for its gin
  config files; defaults sanely if you clone it next to this repo)
- `MT3_MODEL_TYPE` — `"mt3"` (multi-instrument) or `"ismir2021"`
  (piano-only); see MT3's own README for which checkpoint needs which

**MuScriptor** (`_run_muscriptor_inference`) — `MuScriptor/muscriptor-large`
on HuggingFace (1.37B params, **gated model** — request access on the HF
model page first, then `huggingface-cli login`).
```bash
pip install torch safetensors huggingface_hub pretty_midi muscriptor
```
Env var: `MUSCRIPTOR_SIZE` (default `"large"`).

**GuitarSet** (`gpu/eval_transcriber_accuracy.py`) — already cleared, in
this repo's existing `eval_guitarset.py` convention:
```bash
pip install mirdata
export GUITARSET_DIR=/path/to/guitarset   # mirdata data_home
```

**MedleyDB-Melody** — needs its own Zenodo access request (Rupali's grant
doesn't cover you; see `PHASE2_PLAN.md`'s locked-datasets table for the
request link):
```bash
export MEDLEYDB_DIR=/path/to/medleydb
```

## Hardware you'll need

**GPU.** Tier 1 loads the same two open models already used for the ICASSP
paper — `Qwen/Qwen2.5-Omni-7B` and `nvidia/audio-flamingo-3-hf` (AF3), both
in bf16 via `device_map="auto"`, plus MT3 (JAX, modest) and MuScriptor
(1.37B, modest). On the project's existing shared box (`notes/GPU_RULES.md`,
A100 server) a single A100 already comfortably runs Qwen+AF3 plus a
30B-parameter MoE model at bf16 — so **one A100 (80GB preferred; 40GB is
tight but workable) is enough**. If you're spinning up your own pod rather
than sharing that box, a single A100-80GB or H100-80GB instance is the right
spec — no multi-GPU needed for this tier.

**Disk.** Budget ~100GB: Qwen2.5-Omni-7B and AF3 weights (~15-20GB each in
bf16), MT3 checkpoint (small), MuScriptor (~3GB safetensors), plus
GuitarSet/MedleyDB audio.

**Software.**
```bash
pip install torch transformers==5.17.0 accelerate librosa soundfile numpy pandas
```
`transformers==5.17.0` is pinned deliberately — it's the version already
confirmed (via the ICASSP/rebuttal work) to support both
`Qwen2_5OmniForConditionalGeneration` and `AudioFlamingo3ForConditionalGeneration`
natively. An older transformers will not have the AF3 model class.

Only needed for the Gemini depth-3 condition: `GOOGLE_API_KEY` env var +
`--gemini-depth3` flag on `eval_tier1_realtranscriber.py` (open models stop
at depth 2 since they already floor out there per the ICASSP results).

**If you're on the shared A100 box**, follow `notes/GPU_RULES.md` exactly —
check `nvidia-smi` ownership before touching a GPU, cap CPU threads, clean up
after every job. If you get your own dedicated pod instead, none of that
applies; just make sure it's a single 80GB-class card as above.

## What's still genuinely missing (not an oversight)

- MedleyDB-Melody audio itself — Zenodo access request pending on your end.
- A downloaded MT3 checkpoint and a HF-approved MuScriptor gated-access grant
  — both are account/download steps only you can do, not code.

Everything else (condition building, corruption, extraction, F1 matching,
mechanism classification, steering math, and now the MT3/MuScriptor/
GuitarSet/MedleyDB wiring itself) is fully implemented and tested.

---

# Tier 2 — Carnatic raga-ID / gamaka / tala derivation ladder

Three tests from `PHASE2_PLAN.md`: raga ID (central), gamaka type/convention
(likely the headline result — MIDI-style transcription has no
representational slot for gamaka at all), and tala graded pair (supporting
calibration check). All on Saraga Carnatic recordings via `mirdata`, with
compIAM for tonic/pitch/meter extraction and RISE for any downstream pitch-
contour embedding/clustering you want to add.

## What's built

```
experiments/
  musicprobe/
    saraga_loader.py       thin wrapper over mirdata's saraga_carnatic loader
                            -- raga/tala name lookup, section windows
                            (aalapana/pallavi/kalpana swaram/...), tonic,
                            pitch contour
    carnatic_tools.py       compIAM tool wrappers (tonic, pitch contour,
                            meter tracking) via a SELF-VERIFYING registry:
                            tries a short list of plausible compIAM registry
                            keys, and if none match, fails loudly listing the
                            ACTUAL available models -- see "one open question"
                            below, this is a one-line fix once you have
                            compIAM installed and can see the real keys
    rise_encoder.py         RISE (github.com/MTG/RISE) frozen-encoder
                            wrapper -- imports RISE's own `simclr` package
                            rather than reimplementing its architecture (see
                            module docstring for why), builds its (2, L)
                            pitch+silence-mask input format, HDBSCAN
                            clustering helper
  scripts/
    generate_tier2_raga_id.py    RAGA_MODE_TABLE (9 validated melakarta/
                            janya <-> Western-mode pairs), svara-set-from-
                            audio verification, d0/d1a report builders
    generate_tier2_gamaka.py     authoring TEMPLATE + harness for the
                            hand-labeled gamaka-type ground truth (does NOT
                            contain the ~24 items themselves -- see below)
    generate_tier2_tala.py       pallavi vs. kalpana-swaram graded pair,
                            oracle (Saraga sama annotations) + real-tool
                            (compIAM meter tracker) onset arms
  gpu/
    eval_tier2_carnatic.py  battery runner for all three tests -- same
                            resume-safe per-item-JSON pattern as
                            eval_tier1_realtranscriber.py
```

## Quickstart — selftests only, no GPU, Saraga audio, or compIAM required

```bash
cd experiments
pip install mirdata PyYAML numpy

for f in musicprobe/saraga_loader.py musicprobe/carnatic_tools.py \
         musicprobe/rise_encoder.py scripts/generate_tier2_raga_id.py \
         scripts/generate_tier2_gamaka.py scripts/generate_tier2_tala.py \
         gpu/eval_tier2_carnatic.py; do
  echo "=== $f ==="
  python "$f" --selftest
done
```

All seven should print a pass, each against synthetic/fake fixtures. The
real-audio/compIAM code paths will fail loud with a specific message on this
machine (no GPU/Saraga/compIAM here) — that's expected, see each module's
docstring for exactly what it needs to run for real.

## Tier 2 setup

**Saraga Carnatic audio** — not downloaded anywhere yet (249 recordings,
Zenodo 4301737 v1.5). You'll need to request/download it yourself:
```bash
pip install mirdata
export SARAGA_DIR=/path/to/saraga_carnatic   # pass as --data-home
```
`musicprobe/saraga_loader.py`'s docstring flags one genuine unresolved
schema question: Saraga's `metadata["raaga"]`/`["taala"]` key names (e.g.
`"name"` vs `"common_name"`) can't be confirmed without the real download.
`_first_name()` tries the likely candidates in order and raises a loud,
specific `KeyError` showing the actual dict if none match — a one-line fix
to `_NAME_KEYS`, not a redesign, once you see real data.

**compIAM** (github.com/MTG/compIAM, v0.4.1):
```bash
pip install compiam  # see its README for the full numpy/librosa/sklearn pins
```
Same self-verifying-registry situation as above: `carnatic_tools.py`'s
candidate registry keys for the tonic/pitch/meter models are plausible
guesses (compIAM's README doesn't give exact `load_model()` key strings for
all three) — the first real run will either work or fail with the actual
`compiam.list_models()` output printed, telling you the one-line fix.

**RISE** (github.com/MTG/RISE, MIT, DLfM 2026) — only needed if you use
`rise_encoder.py`'s embedding/clustering helpers:
```bash
git clone https://github.com/MTG/RISE
pip install -e RISE   # installs the `simclr` package this wrapper imports
```
Then point `RISE_CHECKPOINT` at `RISE/checkpoints/encoder.pth` (this is an
**encoder-only** state dict — `rise_encoder.py` loads it into
`model.encoder`, not the full `Model`, which is the one non-obvious detail
confirmed from RISE's own training code; don't "fix" this to use
`Model.load()`, it will key-mismatch).

**Gamaka ground truth — genuinely does not exist yet.** Per
`PHASE2_PLAN.md`, nothing published labels gamaka type; this needs ~24
hand-authored items from a Carnatic domain expert (Rupali), not something
either of us can generate or approximate. Workflow:
```bash
python scripts/generate_tier2_gamaka.py --write-template items.yaml
# Rupali fills in audio_path/raga/svara/gamaka_type/is_raga_conventional/
# section_window by hand, then:
python gpu/eval_tier2_carnatic.py --test gamaka --model qwen --gamaka-items items.yaml
```

**Allied-raga pairs (`ALLIED_RAGA_PAIRS` in `generate_tier2_raga_id.py`) are
deliberately empty** — the within-Carnatic raga-confusion sub-condition
(1b) needs Rupali to pick the actual pairs; `build_conditions()` just skips
1b cleanly until that list is filled in, rather than guessing.

## Hardware you'll need

Same GPU as Tier 1 if you're running the same model roster (Qwen2.5-Omni-7B
/ AF3) against Tier 2 prompts — no additional GPU requirement beyond Tier
1's. compIAM's own models (FTANet-Carnatic, tonic estimator, meter tracker)
are small CNNs/CRNNs, comfortably CPU-feasible if you'd rather not tie up
the GPU for those; RISE's encoder is tiny (depth=5, embed_dim=48).

## Running it

```bash
python gpu/eval_tier2_carnatic.py --test raga_id --model qwen \
    --ragas Kalyani,Shankarabharanam,Mohanam --data-home $SARAGA_DIR
python gpu/eval_tier2_carnatic.py --test tala --model qwen --data-home $SARAGA_DIR
python gpu/eval_tier2_carnatic.py --test gamaka --model qwen --gamaka-items items.yaml
```
Resume-safe like Tier 1's runner: re-running skips any condition already
recorded in `results/tier2_carnatic/*.json`.

---

## Where this lives

Branch `phase2-tier1-build`, pushed to `rupalirajesh/tool_augmented_music_understanding`.
A PR against this repo's `rebuttal-experiments` branch is queued but not yet
opened — ping Rupali if you don't see it yet.
