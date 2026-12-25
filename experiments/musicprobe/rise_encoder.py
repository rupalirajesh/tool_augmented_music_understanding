"""Tier 2 (PHASE2_PLAN.md) -- RISE as a frozen representation baseline (NOT
retrained; see PHASE2_PLAN.md's "What RISE actually is" section). Loads
RISE's released pretrained encoder (github.com/MTG/RISE,
`checkpoints/encoder.pth`) and extracts pooled embeddings from a pitch
contour, for our own downstream clustering -- NOT reproducing RISE's own
NMI-style eval, which stays theirs to cite, not ours to re-derive
(PHASE2_PLAN.md: "do not reproduce their NMI result as if it were ours").

REAL WIRING, UNEXECUTED, DELIBERATELY NOT A REIMPLEMENTATION: this module
imports RISE's OWN `simclr` package (from a `pip install -e <clone of
github.com/MTG/RISE>`) rather than reimplementing their InceptionTime
`Encoder` class from scratch. That's a deliberate choice, not laziness --
their repo's README only documents the encoder's constructor signature
(`Encoder(embed_dim, depth, num_features)`, defaults embed_dim=48, depth=5)
and high-level description ("an InceptionTime encoder"), not the exact
internal kernel sizes/bottleneck structure a from-scratch reimplementation
would need to get byte-for-byte right to load their checkpoint successfully
-- a wrong guess there fails `load_state_dict` with a confusing key
mismatch, or worse, loads silently into a differently-shaped model.
Importing their real code sidesteps that risk entirely.

Setup needed on the pod:
  git clone https://github.com/MTG/RISE /workspace/RISE
  pip install -e /workspace/RISE
  export RISE_CHECKPOINT=/workspace/RISE/checkpoints/encoder.pth

Verified (via direct repo inspection, not guessed) input/checkpoint facts:
  - `checkpoints/encoder.pth` is an Encoder-ONLY state dict (confirmed from
    `src/simclr/modules/trainer.py`: training saves `self.model.encoder`,
    never the full `Model`) -- load it into `model.encoder`, NOT via
    `Model.load()` (that method expects a full-Model state dict and will
    key-mismatch against this checkpoint).
  - Input is (B, 2, L): channel 0 = pitch in cents relative to tonic,
    normalized to ~[0,1] via `(cents + 4200) / 8400` (confirmed from
    `src/simclr/modules/trainer.py::_project` and `utils.py::normalize`,
    default range [-4200, 4200] cents); channel 1 = a silence mask (1.0
    where the source pitch was NaN/unvoiced, 0.0 elsewhere), computed
    BEFORE NaNs are zeroed in channel 0 (`torch.nan_to_num(pitch, nan=0)`).
  - Downstream embedding = `encoder(input)` average-pooled over time
    (RISE's own `Model.forward` does `fully_connected(gap(encoder(input))
    .squeeze(-1))` -- i.e. GAP happens OUTSIDE the encoder, in `Model`, not
    inside `Encoder.forward` itself, which only returns the raw feature
    map). This module reproduces just the GAP step (mean over the time
    axis) and stops there -- deliberately NOT running `Model`'s final FC
    projection head, since that head's 16-dim output is contrastive-loss-
    specific (SimCLR convention: discard the projector at eval time, keep
    the pooled encoder features) and its weights aren't in the released
    encoder-only checkpoint regardless.
  - Not verified (genuinely unconfirmed -- flagged, not guessed): the exact
    pitch-contour sample rate/hop size RISE trained on. Use whatever hop
    `compiam`'s FTANet-Carnatic or Saraga's own pitch annotation already
    gives (both already tonic-normalizable to cents) -- if embeddings look
    degenerate, this is the first thing to check against RISE's own
    `scripts/pitch.sh` config.

  python -m musicprobe.rise_encoder --selftest
"""
import argparse
import os

CENTS_RANGE = 4200.0  # normalize() default range: [-CENTS_RANGE, +CENTS_RANGE]
_ENCODER_SINGLETON = None


def pitch_hz_to_cents(freqs_hz, tonic_hz: float):
    """Hz -> cents relative to tonic, RISE's own convention
    (`1200 * log2(pitch / tonic)`, `src/pitch/modules/processors.py`).
    Unvoiced (<=0 Hz) frames become NaN, matching RISE's own pipeline
    (zeros -> NaN before interpolation/smoothing on their side; here we
    leave them NaN for `build_rise_input` to turn into the silence mask)."""
    import numpy as np
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    out = np.full_like(freqs_hz, np.nan)
    voiced = freqs_hz > 0
    out[voiced] = 1200.0 * np.log2(freqs_hz[voiced] / tonic_hz)
    return out


def build_rise_input(cents: "np.ndarray"):
    """cents (1-D array, NaN = unvoiced) -> (2, L) float32 array ready for
    RISE's Encoder, per the verified channel construction in the module
    docstring."""
    import numpy as np
    cents = np.asarray(cents, dtype=np.float32)
    silence_mask = np.isnan(cents).astype(np.float32)
    pitch = np.nan_to_num(cents, nan=0.0)
    pitch_norm = (pitch + CENTS_RANGE) / (2 * CENTS_RANGE)
    return np.stack([pitch_norm, silence_mask], axis=0)


def _load_encoder(checkpoint_path: str | None = None, embed_dim: int = 48, depth: int = 5):
    global _ENCODER_SINGLETON
    if _ENCODER_SINGLETON is None:
        import torch
        from simclr.model.model import Model  # RISE's own package, see module docstring

        checkpoint_path = checkpoint_path or os.environ.get("RISE_CHECKPOINT")
        if not checkpoint_path:
            raise RuntimeError(
                "Set RISE_CHECKPOINT to RISE's checkpoints/encoder.pth (and `pip install -e` "
                "a clone of github.com/MTG/RISE first) -- see this module's docstring.")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = Model(embed_dim=embed_dim, out_dim=16, depth=depth, num_features=2).to(device)
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.encoder.load_state_dict(state_dict)  # encoder-only checkpoint -- see docstring
        model.encoder.eval()
        _ENCODER_SINGLETON = (model.encoder, device)
    return _ENCODER_SINGLETON


def embed_pitch_contour(cents, checkpoint_path: str | None = None):
    """cents: 1-D array of tonic-relative cents (NaN = unvoiced -- the
    output of `pitch_hz_to_cents`, called by the caller first) -> a
    (embed_dim,) numpy embedding, RISE's pooled encoder representation (see
    module docstring for why this stops at GAP and doesn't run the
    projection head)."""
    import torch
    encoder, device = _load_encoder(checkpoint_path)
    x = build_rise_input(cents)
    t = torch.from_numpy(x).unsqueeze(0).to(device)  # (1, 2, L)
    with torch.no_grad():
        feat = encoder(t)          # (1, C, T') per module docstring
        pooled = feat.mean(dim=-1)  # GAP, matching Model.forward's `gap(...)` step
    return pooled.squeeze(0).cpu().numpy()


def cluster_embeddings(embeddings, min_cluster_size: int = 5):
    """Our own HDBSCAN clustering over embeddings -- NOT reproducing RISE's
    own eval (their clustering code lives in `src/gamakas/`, bundled with
    their LoRA fine-tuning, not a standalone inference-time utility; using
    sklearn's own HDBSCAN here, present since scikit-learn>=1.3, matches the
    scikit-learn==1.7.1 RISE itself pins). Returns sklearn-style cluster
    labels (-1 = noise)."""
    from sklearn.cluster import HDBSCAN
    import numpy as np
    return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(np.asarray(embeddings))


def _selftest():
    """Pure numpy logic only (cents conversion, channel construction) --
    no RISE checkpoint or GPU needed. The encoder load/forward path needs
    the real `pip install -e <RISE clone>` + checkpoint on the pod."""
    import numpy as np

    freqs = np.array([220.0, 0.0, 233.08, 220.0])  # tonic, silence, +1 semitone, tonic
    cents = pitch_hz_to_cents(freqs, tonic_hz=220.0)
    assert np.isnan(cents[1]), cents
    assert abs(cents[0]) < 1e-6, cents
    assert abs(cents[2] - 100.0) < 1.0, cents  # one semitone = 100 cents
    print("[selftest] pitch_hz_to_cents: OK ->", cents)

    x = build_rise_input(cents)
    assert x.shape == (2, 4), x.shape
    assert x[1, 1] == 1.0 and x[1, 0] == 0.0, "silence mask should flag only the unvoiced frame"
    assert abs(x[0, 1] - 0.5) < 1e-6, "zeroed (nan_to_num) pitch at 0 cents normalizes to 0.5"
    print("[selftest] build_rise_input channel construction: OK ->", x)

    try:
        embed_pitch_contour(cents)
        raise AssertionError("expected a loud failure -- no RISE install/checkpoint here")
    except (RuntimeError, ImportError, ModuleNotFoundError) as e:
        print(f"[selftest] embed_pitch_contour correctly fails loudly on this machine "
              f"(expected -- no RISE install/checkpoint here): {type(e).__name__}: {e}")

    print("[selftest] ALL RISE_ENCODER CHECKS PASSED (cents/channel logic verified here; "
          "the encoder load+forward path needs RISE installed + the real checkpoint, see "
          "module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
