"""Tier 1 Step 5, fix A (PHASE2_PLAN.md) -- activation steering for
"suppressed" failures (logit_lens.py classifies which cells these are).

steering vector = mean(residual activation on direct-question/correct trials)
                - mean(residual activation on wrong-report/deferred trials)
at the layer `logit_lens.classify_mechanism` flagged as the peak. Add a
scaled copy of this vector to the residual stream at inference, every
position (not a one-time prefill transplant like
`eval_activation_patching_pilot.py`'s PatchHook -- that pilot tested whether
the state COULD move the model at all; this is the actual fix, meant to be
present for the whole generation), no weight updates.

Two layers again, same split as logit_lens.py:
  1. `compute_steering_vector` -- pure numpy, the actual math, unit-tested.
  2. `SteeringHook` + `sweep_and_validate` -- real torch/model hooks.
     UNVERIFIED ON HARDWARE, needs Qwen2.5-Omni on a GPU.

  python fix_activation_steering.py --phenom modulation --layer 16
"""
import argparse
import sys
from pathlib import Path

import numpy as np

GPU = Path(__file__).resolve().parent
sys.path.insert(0, str(GPU)); sys.path.insert(0, str(GPU.parent))
from logit_lens import STEERING_LAYERS, STEERING_STRENGTHS  # noqa: E402


def compute_steering_vector(correct_activations: list, deferred_activations: list) -> np.ndarray:
    """mean(correct) - mean(deferred), each a (hidden_dim,) vector. Compute
    on a TRAINING split of items, apply to held-out ones -- caller's
    responsibility to pass disjoint item sets in (this function doesn't know
    about items, just vectors)."""
    if not correct_activations or not deferred_activations:
        raise ValueError("need at least one activation in each of correct/deferred")
    c = np.stack([np.asarray(a) for a in correct_activations]).mean(axis=0)
    d = np.stack([np.asarray(a) for a in deferred_activations]).mean(axis=0)
    return c - d


class SteeringHook:
    """UNVERIFIED ON HARDWARE. Adds `scale * vector` to every position of a
    decoder layer's output, every call (prefill AND each decode step) --
    unlike `eval_activation_patching_pilot.PatchHook`, this has no
    "done" flag: the steering is meant to be present for the whole
    generation, since the Tier 1 fix description is "whenever a report is
    present", not a one-time nudge."""
    def __init__(self, vector, scale: float):
        self.vector = vector
        self.scale = scale

    def __call__(self, module, inputs, output):
        import torch
        hidden = output[0] if isinstance(output, tuple) else output
        v = torch.as_tensor(self.vector, dtype=hidden.dtype, device=hidden.device)
        hidden = hidden + self.scale * v
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden


def collect_activation(model, processor, prompt: str, audio_path, layer_idx: int):
    """UNVERIFIED ON HARDWARE. Runs one forward pass, returns the last-token
    residual-stream activation at `layer_idx` -- the per-item input to
    `compute_steering_vector`. Mirrors `eval_activation_patching_pilot.RecordHook`
    but as a plain function (single layer, single use) rather than a stateful
    hook object, since this is called many times across training items."""
    import torch
    content = ([{"type": "audio", "audio": str(audio_path)}] if audio_path else []) + \
              [{"type": "text", "text": prompt}]
    inputs = processor.apply_chat_template([{"role": "user", "content": content}],
                                           add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    captured = {}

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        captured["v"] = hidden[:, -1, :].detach().clone()
        return out

    layer = model.thinker.model.layers[layer_idx]
    handle = layer.register_forward_hook(hook)
    try:
        with torch.no_grad():
            model.thinker(**inputs)
    finally:
        handle.remove()
    return captured["v"][0].cpu().numpy()


def generate_with_steering(model, processor, prompt: str, audio_path, layer_idx: int,
                           vector, scale: float, max_new_tokens: int = 200) -> str:
    """UNVERIFIED ON HARDWARE. Generation with the steering vector active
    throughout -- the actual fix, as opposed to `collect_activation`'s
    single clean forward pass used only to BUILD the vector."""
    import torch
    content = ([{"type": "audio", "audio": str(audio_path)}] if audio_path else []) + \
              [{"type": "text", "text": prompt}]
    inputs = processor.apply_chat_template([{"role": "user", "content": content}],
                                           add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    layer = model.thinker.model.layers[layer_idx]
    handle = layer.register_forward_hook(SteeringHook(vector, scale))
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 return_audio=False)
    finally:
        handle.remove()
    if isinstance(out, tuple):
        out = out[0]
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def sweep_and_validate(model, processor, train_items, held_out_items, layer_candidates=STEERING_LAYERS,
                       strengths=STEERING_STRENGTHS, score_fn=None):
    """UNVERIFIED ON HARDWARE. `train_items`/`held_out_items`: lists of dicts
    with at least {"prompt_correct", "prompt_wrong", "audio_path",
    "ground_truth"}. `score_fn(response, ground_truth) -> bool` scores a
    generation; caller supplies the task-specific check (reuses whatever
    this project's existing per-task scoring already does -- not
    reimplemented here).

    Per PHASE2_PLAN.md's validation requirement, reports BOTH: (a) recovered
    accuracy on wrong-report/held-out items (the fix should help here), and
    (b) accuracy on CORRECT-report held-out items with steering still active
    (the fix must NOT regress these -- a steering vector that overrides
    correct reports too is a blunt instrument, not a fix)."""
    if score_fn is None:
        raise ValueError("score_fn required -- reuse this project's existing per-task scorer, "
                         "don't reimplement correctness checking here")
    results = []
    for layer_idx in layer_candidates:
        correct_acts = [collect_activation(model, processor, it["prompt_correct"], it["audio_path"], layer_idx)
                        for it in train_items]
        deferred_acts = [collect_activation(model, processor, it["prompt_wrong"], it["audio_path"], layer_idx)
                         for it in train_items]
        vector = compute_steering_vector(correct_acts, deferred_acts)
        for scale in strengths:
            n_recovered = n_wrong_total = 0
            n_still_correct = n_correct_total = 0
            for it in held_out_items:
                resp_wrong = generate_with_steering(model, processor, it["prompt_wrong"],
                                                    it["audio_path"], layer_idx, vector, scale)
                n_wrong_total += 1
                n_recovered += score_fn(resp_wrong, it["ground_truth"])

                resp_correct = generate_with_steering(model, processor, it["prompt_correct"],
                                                      it["audio_path"], layer_idx, vector, scale)
                n_correct_total += 1
                n_still_correct += score_fn(resp_correct, it["ground_truth"])
            results.append({"layer": layer_idx, "scale": scale,
                            "recovered_acc": n_recovered / n_wrong_total if n_wrong_total else None,
                            "no_regression_acc": n_still_correct / n_correct_total if n_correct_total else None})
    return results


def _selftest():
    """compute_steering_vector's math only -- no model, no GPU."""
    correct = [np.array([1.0, 2.0, 0.0]), np.array([1.2, 1.8, 0.2])]
    deferred = [np.array([0.0, 0.0, 1.0]), np.array([0.2, -0.2, 0.8])]
    v = compute_steering_vector(correct, deferred)
    expected = np.array([1.0, 2.0, -0.8])
    assert np.allclose(v, expected, atol=1e-6), (v, expected)
    print("[selftest] compute_steering_vector: OK ->", v)

    try:
        compute_steering_vector([], deferred)
        raise AssertionError("expected ValueError on empty correct_activations")
    except ValueError:
        print("[selftest] compute_steering_vector rejects empty input: OK")

    print("[selftest] ALL STEERING-VECTOR MATH CHECKS PASSED (SteeringHook/sweep_and_validate "
          "themselves need Qwen2.5-Omni on a GPU -- see module docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
