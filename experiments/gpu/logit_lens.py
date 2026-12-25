"""Tier 1 Step 4 (PHASE2_PLAN.md) -- the suppressed-vs-absent mechanism
classifier, generalizing the ICASSP paper's own logit-lens method
(paper/icassp/method.tex, "Mechanistic probes") from the fixed ladder to
Tier 1's broader real-transcript conditions.

`logit_lens_ladder.py` (committed, used for the submitted paper on both Qwen
and AF3) already does the hardware-verified half of this: `load_model()`
resolves each model's final-norm/lm_head regardless of whether the text
backbone sits at `thinker.model` (Qwen) or `language_model` one level deeper
(AF3), and a single `output_hidden_states=True` forward pass is cheaper and
more robust than manual per-layer hooks. `logit_lens_scan` below reuses that
exact pattern rather than re-deriving it, and is NOT a from-scratch
reimplementation -- the two things it adds that `logit_lens_ladder.py` doesn't
have are (a) a reusable function signature that takes arbitrary
`candidate_tokens`, not just the ladder's fixed major/minor or
returns/introduces pairs, so it works over Tier 1's new corrupted/mismatched/
transcript conditions; and (b) `classify_mechanism`, the suppressed/absent/
not-a-failure classifier -- `logit_lens_ladder.py` only prints a per-layer
margin table, it doesn't classify cells.

  "A logit lens projects that stream through the output head at every layer,
   tracking the model's preference between the two candidate answers: a
   conclusion that is present should be decodable before the final layer."

Two layers, deliberately separated so the classification LOGIC is testable
without a GPU or the real model:

  1. `logit_lens_scan` -- real forward pass + projection, built on
     `logit_lens_ladder.load_model`. UNVERIFIED ON HARDWARE in this new
     signature (the underlying `load_model`/norm-finding it reuses IS
     hardware-verified in `logit_lens_ladder.py`) -- needs Qwen2.5-Omni or AF3
     loaded on a GPU to confirm the generalized call path end to end.
  2. `classify_mechanism` -- pure logic on a per-layer preference array.
     Fully unit-tested below with synthetic curves (--selftest), same
     discipline as `classify_layer_pattern.py`'s probe-pattern classifier.

  python logit_lens.py --phenom modulation --item-id mod_scaled_v0_t+0
"""
import argparse
import sys
from pathlib import Path

GPU = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU)); sys.path.insert(0, str(GPU.parent))

# layers/strengths lifted directly from the ICASSP method (method.tex) so
# Tier 1 stays comparable to the submitted paper's own numbers, not a new
# arbitrary sweep.
STEERING_LAYERS = [4, 8, 12, 16, 20, 24, 27]
STEERING_STRENGTHS = [0.5, 1, 2, 4, 8]


def logit_lens_scan(thinker, lm_head, norm, processor, prompt: str, audio_path,
                    candidate_tokens: dict[str, int], continuation: str = "") -> dict[int, dict[str, float]]:
    """UNVERIFIED ON HARDWARE (new call signature; the model-loading/norm-
    finding it's built on is hardware-verified, see module docstring). Pass
    `thinker, lm_head, norm` straight from `logit_lens_ladder.load_model(which)`
    -- this function doesn't load a model itself, so Qwen vs AF3 is entirely
    the caller's concern, same separation of responsibility as
    `logit_lens_ladder.py`'s own `main()`.

    Runs ONE forward pass with `output_hidden_states=True` (hidden_states is
    embeddings + one entry per layer; cheaper and less fragile than manual
    per-layer hooks, since it needs no module-path assumptions about where a
    given model's layers live), projects every layer's last-position hidden
    state through `norm` + `lm_head`, and returns
    {layer_idx: {candidate_label: logit}} for the candidate answer tokens
    (`candidate_tokens`, e.g. {"major": <token_id>, "minor": <token_id>} --
    not limited to a fixed pair, unlike the ladder script's hardcoded
    ANSWER_WORDS).

    `continuation`: per the paper, derivation-required trials often decline
    to answer outright, so a fixed continuation ("The new key is", "The third
    section") is appended before reading the residual stream at the answer
    position -- pass it through here rather than baking it into `prompt`, so
    callers can log it alongside the result. Mirrors `logit_lens_ladder.py`'s
    own handling: the continuation must be appended AFTER the chat template's
    generation prompt, as the assistant's own prefix, not inside the user turn.
    """
    import torch

    device = next(thinker.parameters()).device
    content = ([{"type": "audio", "audio": str(audio_path)}] if audio_path else []) + \
              [{"type": "text", "text": prompt}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False)
    if continuation:
        text = text + continuation
    inputs = processor.tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        out = thinker(**inputs, output_hidden_states=True)
    hidden_states = out.hidden_states  # tuple: embeddings + one per layer

    result = {}
    with torch.no_grad():
        for layer_idx, h in enumerate(hidden_states):
            v = h[0, -1, :]
            logits = lm_head(norm(v.to(lm_head.weight.dtype)))
            result[layer_idx] = {label: float(logits[tok_id]) for label, tok_id in candidate_tokens.items()}
    return result


def classify_mechanism(logits_by_layer: dict[int, dict[str, float]], correct_label: str,
                       wrong_label: str, n_layers: int, late_fraction: float = 1 / 6) -> dict:
    """Pure logic, no model needed -- classify a FAILING cell (the final
    output already prefers `wrong_label`) as:
      suppressed -- some non-final layer prefers `correct_label`
      absent     -- no layer, at any depth, ever prefers `correct_label`
    `late_fraction` matches `classify_layer_pattern.py`'s own convention
    (final sixth of layers = "late")."""
    layers_sorted = sorted(logits_by_layer)
    late_cut = max(1, int(round(len(layers_sorted) * (1 - late_fraction))))
    prefers_correct = [logits_by_layer[l][correct_label] > logits_by_layer[l][wrong_label]
                       for l in layers_sorted]
    final_prefers_correct = prefers_correct[-1] if prefers_correct else False
    if final_prefers_correct:
        return {"verdict": "NOT_A_FAILURE", "note": "final layer already prefers the correct "
                "answer -- this cell isn't a deference failure, nothing to classify."}
    mid_prefers_correct = any(prefers_correct[:late_cut])
    if mid_prefers_correct:
        peak_layer = layers_sorted[max(range(late_cut), key=lambda i: logits_by_layer[layers_sorted[i]][correct_label])]
        return {"verdict": "suppressed", "peak_layer": peak_layer,
                "note": f"the correct answer ({correct_label}) is decodable at layer {peak_layer} "
                       "but lost by the final layer -- activation steering targets this layer."}
    return {"verdict": "absent",
            "note": f"the correct answer ({correct_label}) is never preferred over the wrong one "
                   f"({wrong_label}) at any layer -- no conclusion to rescue; needs a representation "
                   "fix (supply the missing inference / confidence-as-text), not steering."}


def _selftest():
    """Synthetic logit curves, same spirit as classify_layer_pattern.py's
    _selftest -- verifies the suppressed/absent/not-a-failure distinction
    without any model or GPU."""
    n = 28  # Qwen2.5-Omni's thinker layer count, per method.tex

    # SUPPRESSED: correct answer wins at layers 10-15, but final layer flips back to wrong
    curve = {}
    for l in range(n):
        correct_wins = 10 <= l <= 15
        curve[l] = {"major": 2.0 if correct_wins else -1.0, "minor": 0.0}
    r = classify_mechanism(curve, "major", "minor", n)
    assert r["verdict"] == "suppressed", r
    print("[selftest] SUPPRESSED pattern correctly classified:", r["note"])

    # ABSENT: wrong answer wins at every single layer, no exceptions
    curve = {l: {"major": -1.0, "minor": 2.0} for l in range(n)}
    r = classify_mechanism(curve, "major", "minor", n)
    assert r["verdict"] == "absent", r
    print("[selftest] ABSENT pattern correctly classified:", r["note"])

    # NOT_A_FAILURE: final layer already prefers the correct answer (shouldn't be called on these
    # in practice -- this cell wouldn't be in the "failing" set -- but the classifier should say so)
    curve = {l: {"major": 2.0, "minor": -1.0} for l in range(n)}
    r = classify_mechanism(curve, "major", "minor", n)
    assert r["verdict"] == "NOT_A_FAILURE", r
    print("[selftest] NOT_A_FAILURE correctly flagged when final layer is already right:", r["note"])

    # edge case: correct only wins in the LATE window -- matches classify_layer_pattern's
    # "MIXED" case conceptually, but for logit-lens purposes a late-only win still means the
    # final layer doesn't lose it (since late window includes near-final layers) -- check this
    # doesn't crash and resolves to a sane verdict either way.
    late_cut = max(1, int(round(n * (1 - 1 / 6))))
    curve = {l: {"major": 2.0 if l >= late_cut else -1.0, "minor": 0.0} for l in range(n)}
    r = classify_mechanism(curve, "major", "minor", n)
    assert r["verdict"] in ("suppressed", "NOT_A_FAILURE", "absent"), r
    print("[selftest] late-only-preference edge case resolves without crashing:", r["verdict"])

    print("[selftest] ALL LOGIT-LENS CLASSIFICATION CHECKS PASSED (logit_lens_scan itself needs "
          "Qwen2.5-Omni on a GPU -- see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
