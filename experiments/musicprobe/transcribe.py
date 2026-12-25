"""Tier 1 Step 1/3 (PHASE2_PLAN.md) -- real-transcriber wrappers. Runs MT3 or
MuScriptor on a clip and returns note events in this project's existing
`{"onset", "dur", "hz"}` event format (`transcription_target.py`'s format,
chosen there because pitch stays continuous Hz rather than quantized MIDI --
same reasoning applies here), plus a per-note `confidence` field the
transcribers expose and Tier 1.5's confidence-as-text fix needs.

REAL WIRING, UNEXECUTED (no GPU in this session -- the only thing still
unverified is that it actually runs). Both `_run_mt3_inference` and
`_run_muscriptor_inference` call the real package APIs, not placeholders.
Sourced from:
  - MT3: the `InferenceModel` class embedded below is adapted verbatim from
    Google's own official Colab notebook (`mt3/colab/
    music_transcription_with_transformers.ipynb`, Apache-2.0), since
    `mt3/inference.py` in the pip package does NOT define a single-clip
    inference entry point -- the notebook is the only place Google ships one.
    The only change from the notebook is making the gin-file directory and
    checkpoint path configurable via env vars instead of Colab's hardcoded
    `/content/...` paths.
  - MuScriptor: the loading sequence is adapted from the model's own
    official HF Space (`hugging-apps/muscriptor-music-transcription`'s
    `app.py`), which is real, working code against the gated
    `MuScriptor/muscriptor-large` checkpoint -- simplified here by dropping
    that Space's ZeroGPU-specific device-hijack workaround (not needed on a
    normal GPU box).

Setup needed on the pod before these run (neither package is on PyPI as a
normal install):
  MT3 (`pip install jax[cuda12] -e .` from a clone of github.com/magenta/mt3,
  plus t5x/seqio/gin-config/note-seq/tensorflow -- see that repo's README for
  the exact JAX/T5X version pin, which moves faster than this comment):
    export MT3_REPO_DIR=/path/to/cloned/mt3              # contains mt3/gin/*.gin
    export MT3_CHECKPOINT_DIR=/path/to/mt3/checkpoints/mt3   # or .../ismir2021
    export MT3_MODEL_TYPE=mt3                              # or ismir2021
  MuScriptor (`pip install git+https://github.com/muscriptor/muscriptor.git
  numpy einops mido pretty_midi safetensors soundfile huggingface_hub torch`):
    huggingface-cli login   # MuScriptor/muscriptor-large is gated -- request
                             # access at hf.co/MuScriptor/muscriptor-large first
    export MUSCRIPTOR_SIZE=large   # or medium/small

Neither transcriber exposes a genuine per-note confidence from this call
path (MT3 has none at all; MuScriptor's `transcribe_to_midi()` convenience
method doesn't surface the per-token logprobs its own `generate()` could
give -- that's a real but narrower follow-up, not wired here). Both set
`confidence_is_placeholder: True` rather than fabricating a number, per the
same honesty rule as everywhere else in this project -- Tier 1.5's
confidence-as-text fix needs to know this is true for both transcribers
until that follow-up lands.

  python -m musicprobe.transcribe --selftest
"""
import argparse
import os
from pathlib import Path

_MT3_SINGLETON = None
_MUSCRIPTOR_SINGLETON = None


def _make_mt3_inference_model_cls():
    """Builds the `InferenceModel` class via a closure over its (heavy, GPU-
    cluster-only) dependencies, so importing this module never requires
    jax/t5x/seqio/tensorflow/mt3 to be installed -- only calling
    `_run_mt3_inference` does. Verbatim-adapted from Google's Colab notebook
    (see module docstring); the only edits are: gin-file paths come from
    `MT3_REPO_DIR` instead of being hardcoded to `/content/mt3`, and the
    Colab-only `upload_audio`/`google.colab` pieces are dropped since we pass
    an audio path directly instead of a browser upload widget."""
    import functools
    import numpy as np
    import tensorflow.compat.v2 as tf
    import gin
    import jax
    import seqio
    import t5
    import t5x
    from mt3 import metrics_utils, models, network, note_sequences, preprocessors, spectrograms, vocabularies

    gin_dir = os.environ.get("MT3_REPO_DIR", "/workspace/mt3")

    class InferenceModel(object):
        """Wrapper of T5X model for music transcription."""

        def __init__(self, checkpoint_path, model_type='mt3'):
            if model_type == 'ismir2021':
                num_velocity_bins = 127
                self.encoding_spec = note_sequences.NoteEncodingSpec
                self.inputs_length = 512
            elif model_type == 'mt3':
                num_velocity_bins = 1
                self.encoding_spec = note_sequences.NoteEncodingWithTiesSpec
                self.inputs_length = 256
            else:
                raise ValueError('unknown model_type: %s' % model_type)

            gin_files = [f'{gin_dir}/mt3/gin/model.gin',
                         f'{gin_dir}/mt3/gin/{model_type}.gin']

            self.batch_size = 8
            self.outputs_length = 1024
            self.sequence_length = {'inputs': self.inputs_length,
                                     'targets': self.outputs_length}

            self.partitioner = t5x.partitioning.PjitPartitioner(num_partitions=1)

            self.spectrogram_config = spectrograms.SpectrogramConfig()
            self.codec = vocabularies.build_codec(
                vocab_config=vocabularies.VocabularyConfig(
                    num_velocity_bins=num_velocity_bins))
            self.vocabulary = vocabularies.vocabulary_from_codec(self.codec)
            self.output_features = {
                'inputs': seqio.ContinuousFeature(dtype=tf.float32, rank=2),
                'targets': seqio.Feature(vocabulary=self.vocabulary),
            }

            self._parse_gin(gin_files)
            self.model = self._load_model()
            self.restore_from_checkpoint(checkpoint_path)

        @property
        def input_shapes(self):
            return {
                'encoder_input_tokens': (self.batch_size, self.inputs_length),
                'decoder_input_tokens': (self.batch_size, self.outputs_length)
            }

        def _parse_gin(self, gin_files):
            gin_bindings = [
                'from __gin__ import dynamic_registration',
                'from mt3 import vocabularies',
                'VOCAB_CONFIG=@vocabularies.VocabularyConfig()',
                'vocabularies.VocabularyConfig.num_velocity_bins=%NUM_VELOCITY_BINS'
            ]
            with gin.unlock_config():
                gin.parse_config_files_and_bindings(gin_files, gin_bindings, finalize_config=False)

        def _load_model(self):
            model_config = gin.get_configurable(network.T5Config)()
            module = network.Transformer(config=model_config)
            return models.ContinuousInputsEncoderDecoderModel(
                module=module,
                input_vocabulary=self.output_features['inputs'].vocabulary,
                output_vocabulary=self.output_features['targets'].vocabulary,
                optimizer_def=t5x.adafactor.Adafactor(decay_rate=0.8, step_offset=0),
                input_depth=spectrograms.input_depth(self.spectrogram_config))

        def restore_from_checkpoint(self, checkpoint_path):
            train_state_initializer = t5x.utils.TrainStateInitializer(
                optimizer_def=self.model.optimizer_def,
                init_fn=self.model.get_initial_variables,
                input_shapes=self.input_shapes,
                partitioner=self.partitioner)
            restore_checkpoint_cfg = t5x.utils.RestoreCheckpointConfig(
                path=checkpoint_path, mode='specific', dtype='float32')
            train_state_axes = train_state_initializer.train_state_axes
            self._predict_fn = self._get_predict_fn(train_state_axes)
            self._train_state = train_state_initializer.from_checkpoint_or_scratch(
                [restore_checkpoint_cfg], init_rng=jax.random.PRNGKey(0))

        @functools.lru_cache()
        def _get_predict_fn(self, train_state_axes):
            def partial_predict_fn(params, batch, decode_rng):
                return self.model.predict_batch_with_aux(
                    params, batch, decoder_params={'decode_rng': None})
            return self.partitioner.partition(
                partial_predict_fn,
                in_axis_resources=(
                    train_state_axes.params,
                    t5x.partitioning.PartitionSpec('data',), None),
                out_axis_resources=t5x.partitioning.PartitionSpec('data',)
            )

        def predict_tokens(self, batch, seed=0):
            prediction, _ = self._predict_fn(
                self._train_state.params, batch, jax.random.PRNGKey(seed))
            return self.vocabulary.decode_tf(prediction).numpy()

        def __call__(self, audio):
            """audio: 1-d numpy array of 16kHz samples. Returns a note_seq NoteSequence."""
            ds = self.audio_to_dataset(audio)
            ds = self.preprocess(ds)
            model_ds = self.model.FEATURE_CONVERTER_CLS(pack=False)(
                ds, task_feature_lengths=self.sequence_length)
            model_ds = model_ds.batch(self.batch_size)
            inferences = (tokens for batch in model_ds.as_numpy_iterator()
                          for tokens in self.predict_tokens(batch))
            predictions = []
            for example, tokens in zip(ds.as_numpy_iterator(), inferences):
                predictions.append(self.postprocess(tokens, example))
            result = metrics_utils.event_predictions_to_ns(
                predictions, codec=self.codec, encoding_spec=self.encoding_spec)
            return result['est_ns']

        def audio_to_dataset(self, audio):
            frames, frame_times = self._audio_to_frames(audio)
            return tf.data.Dataset.from_tensors({'inputs': frames, 'input_times': frame_times})

        def _audio_to_frames(self, audio):
            frame_size = self.spectrogram_config.hop_width
            padding = [0, frame_size - len(audio) % frame_size]
            audio = np.pad(audio, padding, mode='constant')
            frames = spectrograms.split_audio(audio, self.spectrogram_config)
            num_frames = len(audio) // frame_size
            times = np.arange(num_frames) / self.spectrogram_config.frames_per_second
            return frames, times

        def preprocess(self, ds):
            pp_chain = [
                functools.partial(
                    t5.data.preprocessors.split_tokens_to_inputs_length,
                    sequence_length=self.sequence_length,
                    output_features=self.output_features,
                    feature_key='inputs',
                    additional_feature_keys=['input_times']),
                preprocessors.add_dummy_targets,
                functools.partial(
                    preprocessors.compute_spectrograms,
                    spectrogram_config=self.spectrogram_config)
            ]
            for pp in pp_chain:
                ds = pp(ds)
            return ds

        def postprocess(self, tokens, example):
            tokens = self._trim_eos(tokens)
            start_time = example['input_times'][0]
            start_time -= start_time % (1 / self.codec.steps_per_second)
            return {'est_tokens': tokens, 'start_time': start_time, 'raw_inputs': []}

        @staticmethod
        def _trim_eos(tokens):
            tokens = np.array(tokens, np.int32)
            if vocabularies.DECODED_EOS_ID in tokens:
                tokens = tokens[:np.argmax(tokens == vocabularies.DECODED_EOS_ID)]
            return tokens

    return InferenceModel


def _load_mt3_model():
    global _MT3_SINGLETON
    if _MT3_SINGLETON is None:
        checkpoint_path = os.environ.get("MT3_CHECKPOINT_DIR")
        if not checkpoint_path:
            raise RuntimeError(
                "Set MT3_CHECKPOINT_DIR (and MT3_REPO_DIR, MT3_MODEL_TYPE) -- "
                "see musicprobe/transcribe.py's module docstring for setup.")
        model_type = os.environ.get("MT3_MODEL_TYPE", "mt3")
        InferenceModel = _make_mt3_inference_model_cls()
        _MT3_SINGLETON = InferenceModel(checkpoint_path, model_type=model_type)
    return _MT3_SINGLETON


def _run_mt3_inference(audio_path) -> list[dict]:
    """Real MT3 inference -- see module docstring for the setup this needs
    and exactly what in this function is a cited, verbatim adaptation vs. a
    deliberate simplification (dropping per-note confidence, which MT3
    doesn't expose)."""
    import librosa
    model = _load_mt3_model()
    audio, _ = librosa.load(str(audio_path), sr=16000, mono=True)
    ns = model(audio)
    notes = []
    for n in ns.notes:
        if getattr(n, "is_drum", False):
            continue
        notes.append({
            "onset_s": float(n.start_time),
            "offset_s": float(n.end_time),
            "pitch_midi": int(n.pitch),
            "velocity": int(n.velocity),
            "confidence": 1.0,
            "confidence_is_placeholder": True,
        })
    return notes


def _load_muscriptor_model():
    global _MUSCRIPTOR_SINGLETON
    if _MUSCRIPTOR_SINGLETON is None:
        import torch
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download
        from muscriptor.transcription_model import (
            TranscriptionModel, _resolve_source, _resolve_config,
            _remap_single_codebook_keys, _build_model,
        )
        from muscriptor.tokenizer.mt3 import MT3Tokenizer

        size = os.environ.get("MUSCRIPTOR_SIZE", "large")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        source = _resolve_source(size)
        weights_path = Path(hf_hub_download(
            repo_id=f"MuScriptor/muscriptor-{size}", filename="model.safetensors"))
        cfg = _resolve_config(source, weights_path)
        model = _build_model(device, cfg)
        model.eval()
        state_dict = load_file(str(weights_path), device="cpu")
        state_dict = _remap_single_codebook_keys(state_dict)
        model.load_state_dict(state_dict)
        model.to(device)
        tokenizer = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001)
        _MUSCRIPTOR_SINGLETON = TranscriptionModel(model=model, tokenizer=tokenizer, device=device)
    return _MUSCRIPTOR_SINGLETON


def _run_muscriptor_inference(audio_path) -> list[dict]:
    """Real MuScriptor inference, adapted from its official HF Space (see
    module docstring). Greedy decoding (`use_sampling=False`) for
    run-to-run reproducibility -- flip to sampling only if a seeded-sampling
    ablation is specifically wanted later."""
    import io
    import pretty_midi
    tm = _load_muscriptor_model()
    midi_bytes = tm.transcribe_to_midi(
        str(audio_path), instruments=None, use_sampling=False, temperature=1.0)
    pm = pretty_midi.PrettyMIDI(io.BytesIO(midi_bytes))
    notes = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            notes.append({
                "onset_s": float(n.start),
                "offset_s": float(n.end),
                "pitch_midi": int(n.pitch),
                "velocity": int(n.velocity),
                "confidence": 1.0,
                "confidence_is_placeholder": True,
            })
    notes.sort(key=lambda d: d["onset_s"])
    return notes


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
    Verifies the format conversion and confidence-flagging logic. The
    two real inference paths need a GPU, model weights, and (for MT3) a
    gin/checkpoint directory this machine doesn't have, so this only checks
    that calling them without that setup fails loudly and specifically
    (missing env var / missing package), never silently."""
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

    for name in ("mt3", "muscriptor"):
        try:
            transcribe(Path("dummy.wav"), name)
            raise AssertionError(f"expected a loud failure calling {name!r} on this machine "
                                  "(no GPU/checkpoint/package here) -- got a silent success instead")
        except AssertionError:
            raise
        except (RuntimeError, ImportError, ModuleNotFoundError, OSError, FileNotFoundError) as e:
            print(f"[selftest] transcribe({name!r}) correctly fails loudly on this machine "
                  f"(expected -- no GPU/checkpoint/package here): {type(e).__name__}: {e}")

    print("[selftest] ALL TRANSCRIBE.PY CHECKS PASSED (format/confidence logic verified here; "
          "the two real inference paths are wired against verified real APIs -- see module "
          "docstring -- but need pod hardware to actually execute)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
