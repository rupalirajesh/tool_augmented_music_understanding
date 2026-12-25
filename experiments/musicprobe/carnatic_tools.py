"""Tier 2 (PHASE2_PLAN.md) -- frozen compIAM tool wrappers: tonic estimation,
Carnatic vocal pitch extraction (FTANet-Carnatic), and Carnatic meter/akshara
tracking. All three are pretrained, inference-only -- nothing here is
trained or fine-tuned, per the plan's "no training required on our side"
scoping for Tier 2.

REAL WIRING, UNEXECUTED, WITH ONE DELIBERATE SELF-VERIFYING SEAM: compIAM's
exact registry KEY STRINGS for these three tools were not independently
confirmed (a research pass against github.com/MTG/compIAM's README/source
confirmed the TOOL NAMES -- "TonicIndianArtMusic", "FTANet-Carnatic", "TCN
Carnatic"/"Beat This Carnatic" -- and the registry mechanism
`compiam.load_model(key, data_home=...)` plus `compiam.list_models()`, but
not the exact key spelling each tool is registered under). Rather than
hardcode a guessed key and risk it silently resolving to the wrong tool (or
failing with a confusing KeyError deep in compiam's own code),
`_load_registry_model` tries a short list of plausible keys and, if none
match, raises an error that prints compIAM's ACTUAL registry -- so fixing
this on the pod (where compIAM is actually installed) is a one-line key-name
change, found immediately, not a guessing exercise.

  python -m musicprobe.carnatic_tools --selftest
"""
import argparse

# Candidate registry keys, in priority order -- see module docstring for why
# these are candidates, not confirmed facts.
_TONIC_KEYS = ("melody:tonic-indian-art-music", "tonic:indian-art-music",
              "melody:tonic", "tonic:multipitch")
_PITCH_KEYS = ("melody:ftanet-carnatic", "melody:ftanet-carnatic-raw-pitch")
_METER_KEYS = ("rhythm:tcn-carnatic", "rhythm:beat-this-carnatic",
              "meter:tcn-carnatic", "rhythm:akshara-pulse-tracker")

_SINGLETONS: dict[str, object] = {}


def _load_registry_model(cache_key: str, candidate_keys: tuple[str, ...], data_home: str | None = None):
    if cache_key in _SINGLETONS:
        return _SINGLETONS[cache_key]
    import compiam
    available = compiam.list_models()
    for key in candidate_keys:
        if key in available:
            model = compiam.load_model(key, data_home=data_home)
            _SINGLETONS[cache_key] = model
            return model
    raise KeyError(
        f"none of {candidate_keys} found in compiam.list_models() -- compIAM's real "
        f"registry key differs from what's guessed here (see module docstring). "
        f"Actual available models: {sorted(available)}")


def estimate_tonic(audio_path, data_home: str | None = None) -> float:
    """Tonic frequency in Hz. compIAM's TonicIndianArtMusic (tool name
    confirmed; registry key guessed, see module docstring)."""
    model = _load_registry_model("tonic", _TONIC_KEYS, data_home)
    result = model.predict(str(audio_path))
    return _as_scalar_hz(result)


def extract_pitch_contour(audio_path, data_home: str | None = None):
    """(times, frequencies_hz) arrays from compIAM's FTANet-Carnatic. No
    confidence score is returned -- confirmed in PHASE2_PLAN.md's dataset
    table ("FTANet-Carnatic returns no confidence score, unlike Melodia"),
    so don't expect one downstream."""
    model = _load_registry_model("pitch", _PITCH_KEYS, data_home)
    result = model.predict(str(audio_path))
    return _as_time_freq_arrays(result)


def track_meter(audio_path, data_home: str | None = None) -> list[float]:
    """Akshara/beat pulse onset timestamps (seconds) from compIAM's Carnatic
    meter tracker (TCN Carnatic or Beat This Carnatic, whichever registry
    key resolves -- see _METER_KEYS)."""
    model = _load_registry_model("meter", _METER_KEYS, data_home)
    result = model.predict(str(audio_path))
    return _as_timestamp_list(result)


def _as_scalar_hz(result) -> float:
    import numpy as np
    if isinstance(result, (int, float)):
        return float(result)
    if isinstance(result, np.ndarray) and result.size == 1:
        return float(result.item())
    if isinstance(result, dict) and "tonic" in result:
        return float(result["tonic"])
    raise TypeError(
        f"estimate_tonic got an unexpected return shape from compIAM: {type(result)!r} = "
        f"{result!r} -- expected a single float Hz value or a {{'tonic': ...}} dict. Inspect "
        "this once on the pod and adjust _as_scalar_hz to match the real shape.")


def _as_time_freq_arrays(result):
    import numpy as np
    if isinstance(result, tuple) and len(result) == 2:
        times, freqs = result
        return np.asarray(times, dtype=float), np.asarray(freqs, dtype=float)
    if isinstance(result, np.ndarray) and result.ndim == 2 and result.shape[1] == 2:
        return result[:, 0].astype(float), result[:, 1].astype(float)
    raise TypeError(
        f"extract_pitch_contour got an unexpected return shape from compIAM: {type(result)!r} "
        "-- expected a (times, freqs) tuple of arrays, or an (N,2) array. Inspect this once on "
        "the pod and adjust _as_time_freq_arrays to match the real shape.")


def _as_timestamp_list(result) -> list[float]:
    import numpy as np
    if isinstance(result, (list, tuple)):
        return [float(x) for x in result]
    if isinstance(result, np.ndarray):
        return [float(x) for x in result.ravel()]
    if isinstance(result, dict) and "onsets" in result:
        return [float(x) for x in result["onsets"]]
    raise TypeError(
        f"track_meter got an unexpected return shape from compIAM: {type(result)!r} -- "
        "expected a flat list/array of timestamps, or an {{'onsets': [...]}} dict. Inspect "
        "this once on the pod and adjust _as_timestamp_list to match the real shape.")


def _selftest():
    """Monkeypatches `compiam` entirely (fake module via sys.modules) so the
    registry-fallback and return-shape-normalization logic is verified
    without compIAM installed -- that logic, not compIAM itself, is what
    this file adds."""
    import sys
    import types
    import numpy as np

    fake_registry = {"melody:tonic-indian-art-music": "TONIC_MODEL",
                     "melody:ftanet-carnatic": "PITCH_MODEL"}
    # meter deliberately NOT in the fake registry, to test the fail-loud path

    class _FakeModel:
        def __init__(self, tag):
            self.tag = tag

        def predict(self, path):
            if self.tag == "TONIC_MODEL":
                return 220.0
            if self.tag == "PITCH_MODEL":
                return (np.array([0.0, 0.01, 0.02]), np.array([220.0, 221.0, 0.0]))
            raise AssertionError("unreachable")

    fake_compiam = types.ModuleType("compiam")
    fake_compiam.list_models = lambda: list(fake_registry.keys())
    fake_compiam.load_model = lambda key, data_home=None: _FakeModel(fake_registry[key])
    sys.modules["compiam"] = fake_compiam

    global _SINGLETONS
    _SINGLETONS = {}

    tonic = estimate_tonic("fake.wav")
    assert tonic == 220.0, tonic
    print("[selftest] estimate_tonic via registry fallback + scalar normalization: OK ->", tonic)

    times, freqs = extract_pitch_contour("fake.wav")
    assert len(times) == 3 and freqs[0] == 220.0
    print("[selftest] extract_pitch_contour via registry + (times,freqs) normalization: OK")

    try:
        track_meter("fake.wav")
        raise AssertionError("expected a loud KeyError -- meter key isn't in the fake registry")
    except KeyError as e:
        print(f"[selftest] missing registry key fails loudly, listing the real registry "
              f"(expected): {e}")

    try:
        _as_scalar_hz("not a number")
        raise AssertionError("expected a loud TypeError for an unexpected return shape")
    except TypeError as e:
        print(f"[selftest] unexpected compIAM return shape fails loudly (expected): {e}")

    del sys.modules["compiam"]
    print("[selftest] ALL CARNATIC_TOOLS CHECKS PASSED (compiam.load_model's ACTUAL registry "
          "keys need a real compIAM install to confirm -- see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
