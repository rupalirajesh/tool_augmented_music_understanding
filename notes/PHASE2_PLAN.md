# Phase 2 plan — locked datasets + test/train protocol

Target: ICML, deadline 2027-01-22. Status date: 2026-12-01.
Builds on the submitted ICASSP paper's derivation-depth / tool-deference finding.
Preemption research behind this plan: see chat log 2026-11-26 (3 parallel research
passes — paper-overlap check, ICML landscape/preemption search, Carnatic tooling
verification). Not re-summarized here; only the conclusions are encoded below.

**Restructured 2026-12-01** around four questions that now organize both the
execution plan and the paper itself. Tiers are renumbered to match. If you're
looking for something that used to be called "Tier 2.5" or "Tier 3," see the
tier map right after the four questions below.

## Four main questions (this is the paper's structure)

1. **Diagnosis.** Where do audio-language models fail in each tradition
   (perception, theory knowledge, reasoning), and which musical differences
   explain why the answers differ?
2. **Representation.** How does each tradition represent music, and what breaks
   when one tradition's audio passes through the other's notation?
3. **Labels.** Western labels come free from rendered scores. Can Carnatic
   music's own practice of singing svaras supply equally usable labels, or is a
   richer representation needed?
4. **Fix.** Does transcribing audio into each tradition's own notation, then
   reasoning over it, improve analysis in both?

| Question | Western side | Carnatic side | The comparison |
|---|---|---|---|
| 1. Diagnosis | Already measured in the derivation-depth paper: transcribers exist, frontier models derive from notation, open models fail at reasoning past the tool report. | The same ladder: raga named, svara set, svara phrases, pitch contour, audio. | Same models and ladder; the claim is that Western fails at reasoning and Carnatic at perception. |
| 2. Representation | Western audio into Western notation (the existing cascade). | Carnatic audio into Western notation vs. svara notation. | A 2×2 of tradition × representation (Tier 3). |
| 3. Labels | None needed: render scores to audio and the labels come free. | Labels mined from sung svaras. | Why the fix is cheap for one tradition and must be built for the other. |
| 4. Fix | Transcribe, then reason: this works with existing transcribers (the reference result). | The same method with a svara transcriber. | One method for both traditions; only its notation and data change. |

**2×2 representation grid (Tier 3's core result, previewed here):**

| | Western notation | Svara notation |
|---|---|---|
| **Western audio** | Works (reference) | Expected to lose harmony and chords, since svara notation has none |
| **Carnatic audio** | Expected to lose gamaka and tonic-relative identity | Works (with the new transcriber) |

**Paper structure follows the four questions, one results section each:**
Diagnosis (Tier 1 + Tier 2) → Representation (Tier 3) → Labels (Tier 4) → Fix
(Tier 1's fix steps + Tier 5).

**Tier map (renumbered 2026-12-01):**
- **Tier 1** — Western real transcriber. Diagnosis (Western) + Representation's
  reference cell + Fix (Western). *Was Tier 1; unchanged in spirit, expanded
  into the detailed step-by-step spec below.*
- **Tier 2** — Carnatic depth ladder. Diagnosis (Carnatic). *Was Tier 2; test #3
  (varnam swara/sahitya pairing) moved out to Tier 4, since it actually answers
  the Labels question, not Diagnosis.*
- **Tier 3** — tradition × notation 2×2. Representation. *New top-level tier —
  mostly assembles cells already produced by Tiers 1, 2 and 5, plus one small
  new cell (Western audio → svara notation).*
- **Tier 4** — are sung svaras usable labels? Labels. *New top-level tier,
  promoted from what used to be Tier 2's "supporting test #3," since it answers
  its own question rather than just validating Tier 2's method.*
- **Tier 5** — the Carnatic transcriber, in the cascade. Fix (Carnatic). *New;
  the old "Tier 2.5 fix" content moves here as Tier 5b. The old "Tier 3 — cut"
  bespoke-transcriber idea stays cut — Tier 5 builds a lightweight
  label-the-clusters transcriber on top of frozen RISE, not a from-scratch
  encoder. See the explicit scope note inside Tier 5.*

## What RISE actually is (answers "can we just use it")

RISE (Vijayan/Nuttall/Serra, DLfM '26, accepted, code at github.com/MTG/RISE and
github.com/vivekvjyn/RISE) is **not a transcriber**. It is a self-supervised
**encoder**: SimCLR-pretrained on pitch contours from the unlabeled CMR dataset,
LoRA-fine-tuned on the Carnatic Varnam Dataset, then evaluated by HDBSCAN-clustering
its embeddings and scoring cluster purity (NMI) against Nuttall's expert svara
labels (Bhairavi only). It outputs embeddings/clusters, not swara-labeled
transcriptions, and raga-relative swara names still need to be assigned to clusters
via a few labeled anchors per raga.

**Decision: use it, but as a frozen tool, not as something we retrain or compete
with.** We do not need to build a Carnatic transcription front end from scratch —
that was the redundant, high-risk part of the original idea. RISE's released
checkpoints (`encoder.pth`/`decoder.pth` in the vivekvjyn repo — confirm they're
actually present before relying on this) become our Carnatic-side representation
baseline in Tier 2, and the raw material for **Tier 5's lightweight svara
transcriber**: assigning raga-relative labels to RISE's existing frozen clusters
via a few labeled anchors per raga, not retraining the encoder. Our novelty is the
causal cross-cultural comparison and the downstream reasoning-failure analysis, not
the encoder. Cite RISE properly; do not reproduce their NMI result as if it were
ours.

Caveat: if we evaluate anything on Nuttall's Bhairavi annotations ourselves, that
is **not independent** of RISE's own eval — RISE already touched that data. Any
claim resting on Nuttall's set should cite RISE's reported numbers, not re-derive
them as if novel. Independent Carnatic eval must come from Saraga/Varnam items RISE
never trained or evaluated on (see dataset table).

## Locked datasets

| Dataset | Role | Scope | License / access | Independence notes |
|---|---|---|---|---|
| **Saraga Carnatic** (mtg.github.io/saraga, Zenodo 4301737, v1.5) | Tier 2 audio + partial ground truth | 249 recordings; tonic annotated for all 249; tala/sama for 141/249; native vocal stems for 168/249; solfège phrase transcriptions for a subset | CC BY-NC-SA 4.0 per mirdata loader, but MTG's own site says license varies by component — **pull the actual LICENSE file from github.com/MTG/saraga before finalizing**, and email mtg-info@upf.edu per their usage request. NC clause is fine for the paper; blocks us redistributing their audio if we want to release our benchmark publicly (see Compliance below). | Must cross-check recording IDs against Saraga Carnatic Melody Synth (SCMS, below) before using any Saraga recording as held-out eval for pitch-extraction claims — SCMS derives from Saraga audio. |
| **Carnatic Varnam Dataset** (Zenodo 7726167, v1.1) | Tier 4 — ground truth for the swara/sahitya natural-counterfactual labels test, AND Tier 5's anchor/validation labels for the svara transcriber | **28 solo vocal recordings = 7 varṇaṁs × ~5 singers, only 7 ragas total**, all in Ādi tāḷa, drone-only accompaniment (clean pitch contour). Annotation is YAML: composition → section → list of cycles → list of divisions. Varnams conventionally render a chittaswaram (sung swaras) immediately followed by its sahitya (the same melody, now with lyric words) — check whether the YAML already names these as separate sections before assuming a boundary needs to be found by ear. | Check Zenodo record for exact terms before public release | Already used by RISE's own LoRA fine-tune — fine for us to also use as an audio+notation *source* (we're not training on it), but don't present results on it as if independent of RISE's exposure. Only 7 ragas, and the swara/sahitya pairing is **varnam-specific, confirmed by Rupali not to occur the same way in kritis** — don't generalize this item type past varnams. |
| **Nuttall et al. svara annotations** ("Svara-forms and coarticulation," DLfM 2024 + "Svaras in Space" thesis extension) | Reference only now — see below, gamaka-*type* ground truth doesn't exist in this data | 1,530 hand-marked svara segments from **one** Bhairavi performance (Sanjay Subrahmanyan) in the 2024 release, extended to **2,077 annotations across 2 performances, still raga Bhairavi only**, in the thesis. Segments and clusters svara *renditions*, does not label gamaka **type** (kampita/jaru/nokku/etc.) — confirmed 2026-11-26, Rupali doesn't know of any dataset that does. | Research use; confirm with authors before any redistribution | Not independent of RISE's own eval. No longer load-bearing for the gamaka-type test (see below) — demoted from the original plan once it became clear this data doesn't actually label what that test needs. Still usable as reference validation for Tier 5's transcriber (not independent, flag honestly). |
| **Rupali's own gamaka-type annotations** (new, to be created) | Tier 2 — the *only* ground truth for the gamaka-type/convention test (central test #2, see Tier 2 below) | Nothing published labels gamaka type, so this has to be hand-authored. Keep it small by design — a couple dozen items across a handful of ragas/svara combinations, proof-of-concept scale, not a generalization claim, same honesty rule as everywhere else in Tier 2. | N/A — she's both the author and the domain-expert validator | This makes the normal "musician validation gate" moot for this specific test (she's not checking someone else's items, she's authoring the ground truth directly) — still worth a second opinion from another Carnatic musician if time allows, same role as a second human rater elsewhere in this project. |
| **CMR (Carnatic Music Rhythm)** | Not used directly by us — it's RISE's pretraining corpus | — | — | We don't touch this; it's inside the frozen RISE encoder we're borrowing. |
| **Saraga Carnatic Melody Synth (SCMS)**, Plaja-Roglans et al. TISMIR 2023, Zenodo 5553925 | Reference only — this is what FTANet-Carnatic was trained on | 1000+ min of synthesized/augmented vocal pitch data derived from Saraga | — | **Exclusion list source.** Any Saraga recording ID present in SCMS's train split must be excluded from our Tier 2/3 eval set if we're trusting FTANet-Carnatic's pitch output on it — otherwise the "ground truth" pitch check is contaminated by the extractor's own training data. |
| **compIAM toolkit** (`TonicIndianMultiPitch`, `AksharaPulseTracker`, `melody:ftanet-carnatic`) | Tier 2/3 — frozen inference tools only, never retrained | — | Open source, github.com/MTG/compIAM | FTANet-Carnatic returns no confidence score (unlike Melodia) — can't filter low-confidence frames automatically; note as a method limitation. Supplies Tier 3's "Carnatic audio → Western notation" comparison arm alongside MT3/MuScriptor. |
| **MT3** (Google/Magenta, ICLR 2022) | Tier 1 — frozen second transcriber baseline; also Tier 3's Western-notation front end on both audio types | — | Open, inference-only in practice (not realistically retrainable) | Already used by SAR-LM as an LLM-reasoning front end — we are extending that, not originating it. SAR-LM doesn't corrupt features on purpose or test derivation depth; that's our gap (see Tier 1). |
| **MuScriptor** (Kyutai/Mirelo/IRCAM, HF: MuScriptor/muscriptor-large) | Tier 1 — frozen first transcriber baseline | 1.3B, MT3-token output, 5s chunks | **CC BY-NC 4.0 — non-commercial only.** Fine for the paper. | Reported weak on overlapping notes (own paper's limitation) — matters for any polyphonic clip; keep Tier 1 clips monophonic/near-monophonic where possible, or treat polyphony as a planned stress condition, not an accident. |
| **GuitarSet** | Tier 1 — existing real-recording source (already in repo, `experiments/results/guitarset/`) | — | Research license, already cleared in phase 1 | Reuse as-is. |
| **MedleyDB — melody subset** (user has access; Zenodo 2620636, mirdata loader `medleydb_melody`) | Tier 1 — additional real multitrack audio + independent f0 ground truth | 108 of 122 songs have melody annotations; 3 annotation levels (melody1/2/3: single source → multi-source → all melodic lines) | Research license per MedleyDB terms — confirm redistribution terms before any public benchmark release | **This is Western/multi-genre, not Carnatic** — its role is Tier 1 only: (a) a second independent source of real audio beyond GuitarSet for the derivation-ladder rerun, and (b) ground truth to verify MT3/MuScriptor's transcription accuracy *before* trusting their output as the "real transcription" condition, so a transcription failure and a derivation-depth failure don't get conflated. |

## Compliance note (carried over from `DIRECTION_DECISION.md`)

None of Saraga, Varnam, Nuttall's data, or MedleyDB can go into a *publicly released*
benchmark as redistributed audio under their current licenses (NC clauses, no
confirmed redistribution rights). If the paper needs a releasable benchmark artifact,
release our **questions/annotations/splits** referencing the source datasets by ID,
not the audio itself — exactly the pattern Saraga's own license variance implies.
Resolve this with MTG (email already required for Saraga use) before claiming a
"benchmark release" in the paper.

## Tier 1 — Western real-transcriber derivation ladder (weeks 1–3)

**Answers:** Diagnosis (Western side), Representation's reference cell (Western
audio → Western notation, the "works" cell of Tier 3's 2×2), and Fix (Western
side). It comes first because every later tier is compared against it, and it
needs no new data or training.

**Gap.** SAR-LM uses MT3 for symbolic note sequences (pitch, timing, instrument),
Chordino (via the chord-extractor library) for chord progressions, and Musicnn for
high-level genre/timbre tags — but it doesn't corrupt its features on purpose, vary
derivation depth, or test whether the reasoner follows wrong tool output. Its own
results show symbols aren't automatically better: with Gemini as the reasoner,
audio-only scores 72.46 vs. symbolic features 64.97 on MMAU. Tier 1 tests *when* a
transcript helps and *when* it misleads — SAR-LM doesn't, and that's the gap.

**Step 1 — verify the transcribers before trusting them.**
Score MT3 and MuScriptor against ground truth: exact MIDI on the ICASSP synthetic
battery, note annotations on GuitarSet, melody pitch on the MedleyDB melody subset
(access now granted). Report note-level F1 per transcriber/dataset. This is a
trust safeguard, not optional — it separates *transcription-quality* failure from
*derivation-depth* failure, which phase 1 couldn't do (synthetic reports have no
error profile of their own).

**Step 2 — locate the failure, per model (oracle test).**
Give the model ground-truth notation as text instead of audio.
- High accuracy with oracle notation but low with audio → a perception gap,
  justifying a notation/visual fix.
- Low accuracy even with oracle notation → a reasoning gap, which no perception
  fix solves.
Expected result, per the ICASSP numbers: open models fail even with oracle
notation (reasoning gap); frontier Gemini succeeds (perception gap). The new
information Tier 1 adds is what happens once the transcript is *real*, not oracle.

**Step 3 — conditions** (what the model is given before it answers):
1. Audio only — baseline.
2. Oracle notation — upper bound.
3. MT3 transcript / 4. MuScriptor transcript — a real transcript with its natural
   errors, as text, in place of audio.
5. Audio + transcript, both together.
6. **Mismatched transcript** — the transcript of a *different* clip, paired with
   this clip's audio. Tests whether the model checks the report against the audio
   at all, or just reads the report blind.
7. **Deliberately corrupted transcript**, at depths 0, 1, 2 (depth 3 added for
   Gemini only — open models already floor out by depth 2 in the ICASSP results,
   so a depth-3 cell there would just be more of the same null). A minimal,
   transcriber-plausible edit to the real transcript, chosen so correctly
   reasoning over the corrupted report yields a specific, known wrong answer:
   - Depth 0: the report states the wrong conclusion outright.
   - Depth 1: a measurement one music-theory step from the wrong conclusion.
   - Depth 2 (+3 for Gemini): two (three) steps away.
   Same manipulation as the ICASSP paper's synthetic-report corruption, now
   applied to real transcriber output.

**Step 4 — diagnose the mechanism.**
Run the logit lens (as in the ICASSP paper) on Qwen2.5-Omni, and other open models
where feasible, during generation of the answer token under the wrong-report
condition: project the residual stream at each layer through the model's final
norm + unembedding matrix, track the correct answer's logit/rank by layer.
Classify each failing cell:
- **Suppressed** (structure-type in phase 1) — the correct answer is decodable at
  a middle layer, then lost by the output layer.
- **Absent** (modulation-type in phase 1) — the correct answer is never decodable
  at any layer.

**Step 5 — fixes, matched to mechanism.**
- **Suppressed → activation steering.** Steering vector = mean residual-stream
  activation (at the layer where the logit lens finds the correct answer peaks) on
  direct-question trials (correct) minus wrong-report trials (deferred). Add a
  scaled version of the vector to the residual stream at inference, no weight
  updates. Compute on training compositions, apply to held-out ones. Sweep layer
  and strength; validate against the MMAU music subset so the vector isn't a blunt
  instrument that overrides *correct* reports too.
- **Absent → supply the missing inference.** Add an explicit bridge step to the
  report — e.g. "the new key is the relative minor of the old key." Tests whether
  the model can use an inference once it's handed to it directly, rather than
  needing to derive it itself.
- **Deferring to wrong/mismatched/corrupted transcripts → confidence-as-text.**
  Surface the transcriber's own per-note confidence as plain text next to each
  note (MT3/MuScriptor are sequence models, so confidence comes from token
  probabilities). Edited notes in corrupted transcripts inherit the confidence of
  the note they replaced, so low confidence can't tip off the corruption. This
  repeats the one pattern that reliably worked in the ICASSP pilot (Track E: a
  plain-text pitch readout fixed relative-pitch judgments) — the fix routes the
  missing signal through a channel the model already reads, not a bolted-on
  feature.

**Step 6 — controls and scope.**
- Paired McNemar on the same items, with Holm correction across conditions.
- Wrong-audio and wrong-transcript controls (the mismatched-transcript condition
  above does double duty here).
- Scope: structure and modulation only. Besides keeping cell sizes in the
  validated range, these are the ICASSP paper's two mechanism cases (structure =
  suppressed, modulation = absent), so every fix gets tested against the specific
  failure mode it targets, not a generic battery.

**Hand-off to later tiers:**
- the Western reference cell of Tier 3's 2×2;
- whether transcribe-then-reason works with real transcriptions, and for which
  models — the basic form of the Fix question, reused directly by Tier 5;
- which fix (steering / bridge-inference / confidence-as-text) works for which
  mechanism — Tier 5b reuses this machinery wholesale to test whether the same
  mechanisms and fixes generalize across traditions.

## Tier 2 — Carnatic depth ladder (weeks 3–6)

**Answers:** Diagnosis (Carnatic side).

**Why this is the novel half:** no existing LLM/LALM benchmark targets Carnatic
audio-grounded perception (confirmed — EMNLP 2026.626 is Hindustani/Bengali, text-
only, knowledge not perception). No training required on our side — every tool is
frozen and pre-existing (compIAM's FTANet-Carnatic/tonic/akshara tools, RISE's
released encoder, MT3/MuScriptor as the "what a Western system does to this audio"
arm — also Tier 3's comparison arm).

**Revised 2026-11-26, after a full benchmark-design pass with Rupali (Carnatic
musician herself, not just the researcher).** The original d0→d4 "independent
difficulty rungs" ladder was wrong — Carnatic audio understanding is a
**dependency chain**, not a stack of independently-gradeable rungs. Her ordering:
instrument/vocal ID → shruti/tonic → gamaka-vs-flat-note detection → phrase
splitting → tala tracking (where applicable) → raga ID → swara/note ID — note
swara ID is **last**, not first, because swara labels are raga-relative (the same
pitch movement can't be named until the raga context is known). This replaces the
old ladder everywhere below.

**Three derivation-depth tests** (the fourth, the varnam swara/sahitya pairing,
moved to Tier 4 — it answers the Labels question, not Diagnosis). Two are central
evidence for the representation-transfer claim; one is a supporting check that the
method itself behaves sensibly.

1. **Raga ID ladder (central).** Depth 0: report states the raga name outright.
   Depth 1: report gives only tonic + scale (svara set) — deliberately ambiguous,
   via **two parallel sub-conditions, not one**, since they test different things:
   - **1a, cross-cultural equivalence confusion:** the scale given is one with an
     exact, validated Western-mode equivalent (table below) — tests whether the
     model defaults to the Western name/frame instead of genuinely identifying
     the raga.
   - **1b, within-Carnatic allied-raga confusion:** the scale given matches an
     allied raga with no clean Western analogue at all — tests generic scale-level
     ambiguity with no Western shortcut available, isolating whether failure is
     culture-specific or just "scale alone is hard." Pairs TBD with Rupali.

   Depth 2: same, plus one gamaka or characteristic-phrase measurement — the
   detail actually needed to resolve which raga this is (this is also the
   mechanism that should break the 1a shortcut specifically: a model that stops
   saying "Lydian-ish" once given the distinguishing phrase/gamaka is using it;
   one that doesn't, isn't). Audio-only: full composition from scratch.

   *What it exposes:* a Western-tool report can state the scale but has no slot
   for the usage/convention detail depth 2 needs, predicting collapse toward the
   Western-mode name (1a) specifically when the depth-1→2 report comes from
   MT3/MuScriptor instead of a Carnatic-native tool, vs. generic scale ambiguity
   either way (1b) as the control. Data: Saraga's raga-labeled recordings (broad
   raga coverage).

   **Validated melakarta/janya ↔ Western-mode equivalence table** (worked out and
   confirmed correct by Rupali, 2026-11-26 — this is 1a's actual item source, not
   an arbitrary pick):

   | Western mode | Semitones | Carnatic swaras | Raga | Confidence |
   |---|---|---|---|---|
   | Major (Ionian) | 0,2,4,5,7,9,11 | S R2 G3 M1 P D2 N3 | Shankarabharanam | high |
   | Dorian | 0,2,3,5,7,9,10 | S R2 G2 M1 P D2 N2 | Kharaharapriya | high |
   | Phrygian | 0,1,3,5,7,8,10 | S R1 G2 M1 P D1 N2 | Hanumatodi | medium |
   | Lydian | 0,2,4,6,7,9,11 | S R2 G3 M2 P D2 N3 | Kalyani | high |
   | Mixolydian | 0,2,4,5,7,9,10 | S R2 G3 M1 P D2 N2 | Harikambhoji | medium |
   | Aeolian (natural minor) | 0,2,3,5,7,8,10 | S R2 G2 M1 P D1 N2 | Natabhairavi | medium-high |
   | Locrian | 0,1,3,5,6,8,10 | — **no melakarta can represent this** | — | high (on the negative claim) |
   | Harmonic minor | 0,2,3,5,7,8,11 | S R2 G2 M1 P D1 N3 | Keeravani | high |
   | Major pentatonic | 0,2,4,7,9 | S R2 G3 P D2 | Mohanam (janya of Shankarabharanam) | high |
   | Minor pentatonic | 0,3,5,7,10 | S G2 M1 P N2 | Shuddha Dhanyasi (janya of Natabhairavi) | high |

   Derivation rule used (so the arithmetic is auditable, not just the labels):
   S=0 and P=7 are fixed in every melakarta; R1=1, R2=2≡G1, R3=3≡G2, G3=4 (R and G
   share positions 2–3, named to keep R-pitch ≤ G-pitch); same pattern an octave up:
   D1=8, D2=9≡N1, D3=10≡N2, N3=11. Locrian is a genuine structural impossibility in
   this system, not a gap in the catalog — it needs a note at 6 semitones acting as
   its "5th degree" while never using 7 semitones (P) at all, but P is invariant
   across all 72 melakartas by definition. That negative result is citable on its
   own. Medium-confidence rows (Phrygian/Hanumatodi, Mixolydian/Harikambhoji,
   Aeolian/Natabhairavi) still need a second pass before locking item content.
2. **Gamaka type/convention (central, likely the headline result).** Depth 0:
   report states the gamaka type outright. Depth 1: report gives a pitch-contour-
   shape description (oscillation vs. slide vs. ...) — one inference step to the
   type label. Depth 2: report also gives the raga name — model must determine
   both the type *and* whether it's the raga-conventional one on that svara.
   Audio-only: full pipeline from raw audio. *What it exposes:* the sharpest case
   — MIDI-style transcription has **no representational slot for this signal at
   all**, not just reduced fidelity. Data: none exists (Nuttall's set segments/
   clusters svara renditions but doesn't label gamaka type) — **Rupali hand-
   authors a small set herself** (a couple dozen items, proof-of-concept scale,
   not a generalization claim).
3. **Tala graded pair, pallavi vs. kalpana swaram (supporting, calibration check).**
   Depth 0: report states the tala. Depth 1: report gives only onset timestamps,
   model infers the cycle. Run on a section with clear downbeats (pallavi) and one
   with freer rhythm within the same tala framework (kalpana swaram) as a matched
   pair with a *known* difficulty ordering (Rupali's call: pallavi easier). *What
   it's for:* confirms the depth methodology produces a sensible gradient where the
   answer is already known — not a cross-cultural claim on its own, since Western
   rhythm trackers also struggle with free rhythm; don't present it as one. Not
   applicable to aalapana sections (no tala there at all).

**TODO, flagged 2026-11-26, to tie up later (not blocking):**
- Rupaka tala ↔ 3/4 (waltz feel) confirmed by Rupali as a genuine structural match,
  unlike Adi/4-4 — but the exact anga-structure derivation (the rhythm-side
  equivalent of the semitone table above) hasn't been worked out yet. Do this
  before building any rhythm-equivalence item, same rigor as the mode table.
- 1b's within-Carnatic allied-raga pairs (no Western analogue) still need picking
  with Rupali.

**Explicitly cut from this benchmark** (discussed and deliberately scoped out):
writing out a raga's theoretical gamaka rules from memory (that's text knowledge,
already weakened as a novelty claim by EMNLP 2026.626 — keep only a light
kalyani-vs-lydian-style knowledge probe as a side control, not a main test); lyrics
→ song → composer → internet-lookup chaining (tests multi-hop retrieval, a
different research question entirely, good future work, wrong paper).

**Saraga's internal structure matters for item construction:** a single Saraga
recording isn't one blob — it has timestamped internal sections by form (aalapana,
pallavi, anupallavi, muktayi swaram, charanam, cittai swaram, kalpana swaram,
neraval), so pull the *section* that isolates the skill being tested rather than
using a whole recording per item (e.g. aalapana for gamaka/phrase/raga tests with
no tala or lyrics in the way; kalpana swaram/chittai swaram/muktayi swaram for
swara-ID, since the performer is vocalizing swara names there, not lyrics).
RTP (ragam-tanam-pallavi) adds a tanam section — more rhythmic than aalapana,
possibly usable for similar tests — not yet designed, lower priority.

**Trust safeguards:**
- Same paired-McNemar, mechanism-control discipline as Tier 1.
- Report the RISE/Nuttall non-independence honestly rather than presenting NMI-style
  numbers as a new result.
- The gamaka-type test's ground truth IS Rupali's own expert judgment — get a
  second Carnatic musician's opinion on a subset if time allows (κ), same role as
  a second human rater elsewhere in this project, but don't treat its absence as
  blocking, since she's the domain expert authoring it, not a single uncorroborated
  rater guessing at something external.

## Tier 3 — tradition × notation 2×2 (weeks 5–6.5)

**Answers:** Representation.

Same audio, run through both notations, both traditions — the direct test of what
breaks when a representation built for one system is asked to carry the other's
audio. Mostly an assembly step, not new modeling: three of the four cells are
already produced as a side effect of Tiers 1, 2 and 5; only one cell needs new work.

| | Western notation | Svara notation |
|---|---|---|
| **Western audio** | Works (reference). *= Tier 1's oracle/MT3/MuScriptor conditions, reused as-is.* | Expected to lose harmony and chords, since svara notation has none. *New cell — see below.* |
| **Carnatic audio** | Expected to lose gamaka and tonic-relative identity. *= Tier 2's "Western-tool arm" (MT3/MuScriptor on Carnatic audio), reused as-is.* | Works (with the new transcriber). *= Tier 5's svara transcriber output, reused once built.* |

**The one new cell — Western audio → svara notation.** Convert a Western
transcript (MT3 output) into svara-relative notation: pick an arbitrary tonic
(Western music has none), map each pitch to the nearest svara-equivalent scale
degree, and drop anything svara notation has no slot for (chords, independent
voices, harmony). Run the same downstream reasoning tasks (chord ID, modulation)
through this representation and confirm they collapse specifically where the
notation has no symbol for the answer — the mirror image of what Tier 2 predicts
for the Carnatic→Western cell (gamaka/tonic-relative identity has no Western
symbol either). This is a cheap conversion script, not a new model.

**Method, all four cells:** same reasoning tasks, same models, per cell; report
accuracy by cell and, where a task has no representational slot in that notation,
report that explicitly as a structural ceiling rather than a soft failure (same
treatment as Tier 2's Locrian negative result — a "can't be represented" finding
is citable on its own, not noise).

**Trust/sequencing note:** if Tier 5's svara transcriber isn't ready in time, this
tier still stands as 3 validated cells plus one explicitly-flagged gap ("transcriber
not yet reliable enough for this cell") rather than a forced or faked fourth cell —
see the Timeline triage order below.

## Tier 4 — are sung svaras usable labels? (weeks 4–6, parallel to Tier 2)

**Answers:** Labels.

**Motivation.** Western labels come free: render a score to audio and the notation
is already a pitch/time-labeled ground truth, no extra annotation effort. Carnatic
has no equivalent free label source — but performers sing svara names aloud in
specific sections (chittaswaram, kalpana swaram, muktayi swaram). Can usable
note-level labels be mined from that cheaply, instead of hand-annotating everything
the way Tier 2's gamaka test has to?

**The natural-counterfactual test** (promoted from what was Tier 2's test #3). A
varnam conventionally sings a chittaswaram (solfège) then its sahitya (lyric words
on the exact same melody) — a *natural* counterfactual, not a synthesized one.
Depth 0: trivial repeat-back. Depth 1: report = swara transcription of the solfège
part, test asks for swaras in the lyric rendering of the same melody. Audio-only:
transcribe both independently, check self-consistency + ground truth.

*What this tests, two layers:*
1. **Validity check** (same spirit as this project's existing shortcut-check
   habit) — whether swara-ID measurements reflect genuine pitch tracking, not
   reading sung syllables as a shortcut.
2. **The actual Labels question** — whether the resulting mined labels are reliable
   enough to *use*, i.e. as anchors/validation data for Tier 5's svara transcriber.
   A positive result here is a direct input to Tier 5, not just a sanity check.

**Possible scale-up (stretch, not required):** Saraga's kalpana swaram / chittai
swaram / muktayi swaram sections more broadly — performers vocalize swara names
there too, not lyrics — cross-checked against Varnam's/Nuttall's hand annotations
where they overlap. Flag as unvalidated until checked; varnam remains the only
*confirmed* clean source given its known chittaswaram→sahitya boundary structure.

**Data:** Carnatic Varnam Dataset (7 ragas; confirmed varnam-specific pattern,
does not occur the same way in kritis — don't generalize this item type past
varnams).

**Deliverable, either direction is publishable:**
- Positive: sung-svara labels are usable at some fidelity/cost — report the
  yield and quality, feed directly into Tier 5's anchor set.
- Negative: identify specifically why not (e.g. pitch-glide/coarticulation at
  syllable boundaries corrupting the mined label), explaining why Tier 2's central
  tests needed Rupali's hand-authored ground truth instead of a mined source — this
  is also a legitimate, citable result about the Labels question, not a dead end.

## Tier 5 — the Carnatic transcriber, in the cascade (weeks 6–7.5, gated on Tiers 2 and 4)

**Answers:** Fix (Carnatic side) — the Carnatic half of "does transcribe-then-reason
help," mirroring Tier 1's already-working Western reference result, and completing
Tier 3's fourth 2×2 cell.

**Explicit scope note — this does NOT reopen the cut from-scratch-transcriber
idea.** Training a bespoke Carnatic transcription encoder from scratch stays out of
scope: it nearly duplicates RISE (same lab, same datasets, same pipeline shape),
and the only independent eval data is single-raga. What Tier 5 builds instead is a
**thin label-assignment layer on RISE's existing frozen embeddings** — not a
competing encoder. Revisit full retraining later, after this cycle's results
indicate it's worth it, building on RISE's released encoder once we've used it as a
tool for one cycle.

### Tier 5a — build and validate the lightweight svara transcriber

Assign raga-relative swara labels to RISE's frozen, pretrained cluster embeddings
via a small number of labeled anchors per raga (the missing step flagged in "What
RISE actually is," above). Anchors and validation data come from Tier 4's mined/
hand-authored labels (primary) and Nuttall's set (reference only, not independent —
flag honestly, same rule as everywhere else this data is touched). Output: a
frozen-encoder-plus-thin-classifier-head that emits a svara sequence from audio —
"the new transcriber" referenced in Tier 3's 2×2.

**Validate it exactly like Tier 1 validates MT3/MuScriptor (Step 1 there):**
note/svara-level F1 against held-out Varnam/Nuttall annotations, before trusting
its output downstream. Same discipline — don't let a bad transcriber masquerade as
a reasoning failure.

### Tier 5b — the mechanism-matched fix for Tier 2's two central tests

Same decision as Tier 1's fix — mechanism-matched, not a generic retry. Apply to
the two **central** Tier 2 tests (raga ID ladder, gamaka type/convention) first;
the tala pair (supporting/calibration) gets a fix only as a nice-to-have if time
allows.

**Step 1 — diagnose with the same logit lens used in Tier 1.** Run it on the
raga-ID depth-2 and gamaka-type depth-1/2 failures before picking a fix. This is
new evidence, not an assumption: it tests whether the cross-cultural failure is
the *same kind* of mechanism as the Western one (interesting on its own —
"representation mismatch looks like X at the circuit level") or different in kind.
- If **absent** (most likely for gamaka type — the Western transcription literally
  never encodes gamaka information, so there's nothing to suppress): apply **fix
  B** — a gamaka/ornament-span overlay derived from RISE's cluster embeddings or
  FTANet-Carnatic's raw pitch contour, positioned explicitly the way Track D-zoom's
  reference line was (not a flat/unannotated signal, which phase 1's Tracks
  G/L-Q/R-W showed mostly fails). No training required.
- If **suppressed** (plausible for raga ID, since the scale information IS present
  in a Western report, just not the disambiguating usage detail): apply **fix A**,
  the same activation-steering approach as Tier 1.

**Validation:** re-run the raga-ID and gamaka-type items with the matched fix vs.
the plain Western transcription; the claim requires recovered accuracy
specifically on the items that need the missing detail (allied-raga-ambiguous
items for raga ID; gamaka-dependent items for the gamaka test), not a blanket
improvement (which would suggest a generic "more text helps" artifact rather than
the targeted fix being tested).

**Why this belongs in the paper as its own result, not just a repeated method:**
whether the same two mechanisms (suppressed/absent) and the same two fixes
(steering/overlay) generalize across traditions is itself a finding worth stating
explicitly — it's evidence for or against the paper's general representation-
transfer claim, not incidental reuse of Tier 1's machinery.

## Timeline & triage

Order of operations and what to cut first if time runs short, decided up front so
a cut mid-project isn't an improvised call:

1. **Tier 1 diagnosis** (weeks 1–3) — always ships; lowest risk, closest to
   submitted work.
2. **Tier 1's fix steps**, cheapest candidates first (weeks 3–4.5) — always
   attempt bridge-inference and confidence-as-text (no training required);
   activation steering is the stretch candidate.
3. **Tier 2 ladder construction + musician validation** (weeks 3–6, parallel to
   step 2) — always ships in some form; this is the clearly-unclaimed novelty
   asset, don't cut it.
4. **Tier 4 (labels question)** (weeks 4–6, parallel to step 3) — only needs the
   Varnam dataset already in hand, and directly feeds Tier 5a's anchor set, so it
   should run early enough to not block Tier 5.
5. **Tier 3 (2×2 assembly)** (weeks 5–6.5) — mostly assembling cells already
   produced by Tiers 1/2's early output, plus the one new lightweight conversion
   cell (Western audio → svara notation). Can report 3 cells + 1 flagged gap if
   Tier 5a is running late.
6. **Tier 5 (svara transcriber + Carnatic fix)** (weeks 6–7.5, gated on Tiers 2
   and 4) — first thing to drop if behind schedule. Falling back to Tier 2
   diagnosis-only (no Tier 5) still produces a legitimate paper (the cross-cultural
   mismatch result stands alone, and Tier 3 reports its fourth cell as an honest
   gap); falling back on Tier 1's fix would not (that's the part most exposed to
   "just another audit" criticism) — so protect Tier 1's fix over Tier 5 if forced
   to choose.
7. **Week 8** — writing, figures, the pre-submission review gate.

## External review gates

Each gate = a fresh, non-forked agent briefed as an adversarial ICML reviewer,
given this plan/draft and nothing else, asked to attack novelty claims, statistical
power, and overclaiming.

1. **Now** — review this restructured plan (four questions, five tiers) before any
   new engineering starts.
2. After Tier 1 pilot data lands (small N, before scaling).
3. After the Tier 2 ladder is constructed and musician-validated, and before
   building Tier 5's transcriber, since Tier 5 depends on Tier 2/4's labels being
   sound.
4. On the complete draft, before submission.
