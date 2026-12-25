

## 0. What already exists — reuse, don't rebuild

- `experiments/musicprobe/suite_c_tools.py` — builds the depth-graded tool
  report text (`windowed_harmony_report`, `format_tool_report`) that the
  model is shown. **This already implements the depth/format machinery** —
  Tier 1's job is to feed it measurements from a real transcriber instead of
  from ground-truth MIDI synthesis, not to rebuild depth logic from scratch.
- `experiments/musicprobe/suite_c_probes.py` — `perceive_*`/`restate_*` probes
  that separate "can't perceive the audio" from "can't parse the report" from
  "defers to the report anyway." Extend these to the real-transcript
  conditions so a real-transcription failure isn't mistaken for a
  derivation-depth failure.
- `experiments/musicprobe/paired_eval.py` — `paired_delta()` already does the
  exact stats this needs: McNemar on discordant pairs (pooled over seeds) +
  cluster-bootstrap 95% CI resampling at `stimulus_id` (the correct
  clustering unit — don't resample at the seed or note level). Reuse as-is.
- `experiments/musicprobe/real_music_medleydb.py` — **already built**, blocked
  only on manual Zenodo access to MedleyDB-Melody, which Rupali now has. Point
  `--data-home` at the extracted folder; it already applies the existing
  F0-contour (D-zoom) and text (Track-E-style pitch-tracker-as-text) front
  ends to real recordings. Note its documented gap: no key-label ground
  truth for real MedleyDB audio — don't attempt `key_id` on it.
- `experiments/musicprobe/transcription_target.py` — **the self-transcription
  training-target format is already designed**: a compact JSON event list of
  `{onset, dur, hz}` triples, audio-derived (librosa onset+pitch tracking),
  continuous Hz (not quantized MIDI). If the self-transcription-then-verify
  fix candidate ever gets attempted, this is the target format — don't
  redesign it.
- `experiments/scripts/generate_suite_c_modulation.py` /
  `generate_suite_c_structure.py` — stimulus generators for the two
  phenomena to prioritize (cleanest sweep results per the submitted paper).

## 1. New component — real-transcriber report generator

- Run MT3 and MuScriptor (`MuScriptor/muscriptor-large` on HF, CC BY-NC 4.0)
  inference on each stimulus's audio → note events (onset, offset, pitch,
  confidence).
- Convert note events into the **same text format** `suite_c_tools.
  format_tool_report` already produces from synthetic ground truth, so every
  downstream consumer (probes, prompts, scoring) works unmodified. This is
  the one new adapter function needed: `real_transcript → windowed_harmony_
  report-shaped dict`.
- Validate each transcription against independent ground truth before using
  it: MedleyDB's f0 annotations, or GuitarSet's own annotations for GuitarSet
  clips. Compute note-level F1; exclude clips where the transcriber itself
  fails badly — otherwise a transcription error and a derivation-depth
  reasoning error are indistinguishable downstream.

## 2. New component — corruption injector

- Take a validated real transcript's note events. Perturb a controlled
  number of them (flip a pitch class, shift an octave, shift a chord root)
  so that correctly reasoning over the corrupted report yields a *specific,
  known* wrong answer.
- Feed the corrupted note events through the same `format_tool_report`
  pipeline at each depth level already defined there (depth = report states
  the conclusion outright vs. states a raw measurement requiring composition)
  — same mechanism as the submitted paper's synthetic-report manipulation,
  now applied to a corrupted *real* transcript.

## 3. Run the battery

- Tasks: start with **structure** and **modulation** only (cleanest sweep
  results in the submitted paper) to keep per-cell N in the already-validated
  60–113 range rather than thinning across all 5 tasks.
- Conditions per item: audio-only / oracle symbolic / MT3 transcript /
  MuScriptor transcript / audio+transcript / corrupted transcript (per
  depth). Same model roster as the submitted paper.
- ≥3 generation seeds per cell, matching the existing protocol.
- Run the extended `perceive_*`/`restate_*` probes on the real-transcript
  conditions too.

## 4. Logit-lens diagnosis (new script, mirrors the submitted paper's method)

- For each task/model cell showing deference: during generation of the
  answer token under the wrong-report condition, project the residual stream
  at each layer through the model's final norm + unembedding matrix, track
  the correct answer's logit/rank by layer.
- Classify: **suppressed** if the correct answer's logit rises substantially
  at a middle layer but the final output still doesn't reflect it; **absent**
  if it never rises above chance at any layer.

## 5. Fix A — activation steering (for "suppressed" cells)

- Collect paired activations at the diagnosed layer: direct-question trials
  (no report, model answers correctly) vs. wrong-report trials (model
  defers), same underlying musical fact.
- Steering vector = mean(direct-question-correct activations) −
  mean(wrong-report-deferred activations).
- At inference, add a scaled version of this vector to the residual stream
  at that layer via a forward hook (sweep the scale factor). No weight
  updates.
- Validate: (a) corrupted-report accuracy recovers, (b) correct-report
  accuracy doesn't regress (run the same steering on *correct*-report trials
  — it must not flip a right answer to wrong), (c) effect size tracked via
  `paired_eval.paired_delta`.

## 6. Fix B — confidence-as-text (for "absent" cells)

- Extract MT3/MuScriptor's own frame-level onset/offset confidence.
- Append flagged low-confidence spans as plain text to the report, using the
  same text-formatting convention as the existing pitch-tracker-as-text
  front end (`musicprobe/f0_text.py`).
- Re-run the battery; check whether low-confidence spans get appropriately
  discounted instead of blindly followed.

## 7. Stats and write-up

- `paired_eval.paired_delta` for every condition pair, exactly as the
  submitted paper's analysis does.
- Headline plot: accuracy by derivation depth, per condition (real vs.
  synthetic report), before/after each fix.
