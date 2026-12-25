"""Tier 2 (PHASE2_PLAN.md), test #2 -- gamaka type/convention (central,
"likely the headline result": MIDI-style transcription has no
representational slot for this signal at all, not reduced fidelity).

Depth 0: report states the gamaka type outright. Depth 1: report gives a
pitch-contour-shape description (auto-derived from the real pitch contour
here -- see `describe_contour_shape`, which deliberately never names the
gamaka type, same discipline as the modulation ladder avoiding writing
"raised"/"natural" in its own d1 report). Depth 2: depth 1 + the raga name
-- model must determine both the type AND whether it's the raga-conventional
one on that svara.

GROUND TRUTH DOES NOT EXIST YET, per PHASE2_PLAN.md and user confirmation
(2026-12-25): "nothing published labels gamaka type... Rupali hand-authors
herself (a couple dozen items, proof-of-concept scale)." Per her explicit
instruction, this file builds the AUTHORING TEMPLATE and the full harness
that consumes it -- NOT the ~24 annotated items themselves, which only she
can author (PHASE2_PLAN.md: she's the domain-expert author, not validating
someone else's guess -- "this makes the normal musician-validation gate
moot for this specific test").

Workflow:
  1. Copy GAMAKA_ITEMS_TEMPLATE.yaml, fill in one block per item (audio_path,
     raga, svara, gamaka_type, is_raga_conventional, section_window).
     GAMAKA_TYPE_VOCAB below is a STARTING vocabulary (common Carnatic
     gamaka terms) -- edit it to match your own taxonomy; nothing here
     enforces it beyond a sanity warning.
  2. `python generate_tier2_gamaka.py --build-conditions items.yaml` reads
     the filled-in file, auto-derives each item's depth-1 contour-shape
     description from its real audio (compIAM's FTANet-Carnatic pitch), and
     writes the per-item conditions eval_tier2_carnatic.py consumes.

  python scripts/generate_tier2_gamaka.py --selftest
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Starting vocabulary only -- common Carnatic gamaka terms. Edit freely; this
# project enforces nothing beyond warning if an item uses a term not listed
# here (typos should be caught, deliberate taxonomy choices shouldn't be
# blocked).
GAMAKA_TYPE_VOCAB = [
    "kampita", "jaru", "nokku", "odukkal", "orikkai", "spuritam",
    "pratyahata", "ravai", "kandippu", "tripuccha",
]

TEMPLATE_YAML = """\
# Tier 2 gamaka-type/convention items -- hand-authored ground truth.
# One block per item. gamaka_type and is_raga_conventional are YOUR
# judgment calls as the domain expert (PHASE2_PLAN.md: no automated
# detector or published dataset exists for this). Everything else
# (audio_path, raga, svara, section_window) just locates the clip.
#
# GAMAKA_TYPE_VOCAB (starting point, edit as needed):
#   kampita, jaru, nokku, odukkal, orikkai, spuritam, pratyahata, ravai,
#   kandippu, tripuccha
#
# section_window: [start_seconds, end_seconds] -- the exact span containing
# this one gamaka instance (keep these SHORT and SPECIFIC, not whole
# recordings -- this test is about one gamaka rendition, not a whole raga).

items:
  - item_id: gamaka_001
    audio_path: ""              # path to the Saraga (or other) recording
    raga: ""
    svara: ""                   # which svara this gamaka occurs on, e.g. "G3"
    gamaka_type: ""             # your ground truth
    is_raga_conventional: true  # is this the expected gamaka for this raga+svara?
    section_window: [0.0, 0.0]
    notes: ""                   # optional -- anything worth flagging for a reviewer
"""


def write_template(out_path: Path):
    out_path.write_text(TEMPLATE_YAML)
    print(f"[generate_tier2_gamaka] wrote authoring template -> {out_path}")


def describe_contour_shape(times, cents) -> str:
    """Plain-English description of a pitch-contour SHAPE over one gamaka's
    window -- oscillation count, amplitude, net drift -- deliberately never
    naming the gamaka type itself (that's exactly what depth 1 must still
    require an inference step for). `cents` is already tonic-relative
    (caller converts Hz -> cents before calling this, same convention as
    rise_encoder.pitch_hz_to_cents)."""
    import numpy as np
    cents = np.asarray(cents, dtype=float)
    cents = cents[~np.isnan(cents)]
    if len(cents) < 2:
        return "pitch contour: insufficient voiced data in this window."

    amplitude = float(cents.max() - cents.min())
    # local extrema (sign changes in the first difference) = oscillation count
    d = np.diff(cents)
    sign_changes = int(np.sum(np.diff(np.sign(d[d != 0])) != 0)) if len(d) > 1 else 0
    net_drift = float(cents[-1] - cents[0])
    if abs(net_drift) < 10:
        drift_desc = "no net drift (returns near its starting pitch)"
    elif net_drift > 0:
        drift_desc = f"net upward drift of about {net_drift:.0f} cents"
    else:
        drift_desc = f"net downward drift of about {abs(net_drift):.0f} cents"

    return (f"pitch contour: amplitude ~{amplitude:.0f} cents over this span, "
           f"{sign_changes} direction change(s), {drift_desc}.")


def format_d0_report(gamaka_type: str) -> str:
    return f"gamaka_type: {gamaka_type}"


def format_d1_report(shape_desc: str) -> str:
    return shape_desc


def format_d2_report(shape_desc: str, raga: str) -> str:
    return f"{shape_desc}\nraga: {raga}"


def build_item_conditions(item: dict, data_home: str | None = None) -> dict[str, dict]:
    """Takes one filled-in template item (dict, already yaml.safe_load'd) and
    an audio-derived depth-1 description, returns Tier 2's condition dict.
    ADAPTATION SEAM: needs the real audio file at item['audio_path'] and
    compIAM installed; the report-formatting/description logic itself
    (everything _selftest below exercises) does not."""
    from musicprobe.carnatic_tools import extract_pitch_contour
    from musicprobe.rise_encoder import pitch_hz_to_cents

    start, end = item["section_window"]
    times, freqs = extract_pitch_contour(item["audio_path"], data_home=data_home)
    import numpy as np
    times = np.asarray(times); freqs = np.asarray(freqs)
    mask = (times >= start) & (times <= end)

    # Tonic lookup: this item needs its own tonic_hz field (either filled in
    # by hand in the template, alongside gamaka_type, or looked up once via
    # `musicprobe.saraga_loader.SaragaDataset(data_home).tonic_hz(track)` if
    # the item also carries a Saraga track_id -- not wired here since the
    # template as written doesn't require a track_id, only an audio_path).
    tonic_hz = item.get("tonic_hz")
    if tonic_hz is None:
        raise ValueError(
            f"{item['item_id']!r}: no tonic_hz on this item. Add one to the template entry "
            "directly, or wire a SaragaDataset tonic lookup here if you add a track_id field.")
    cents = pitch_hz_to_cents(freqs[mask], tonic_hz)
    shape_desc = describe_contour_shape(times[mask], cents)

    return {
        "audio": {"prompt_extra": None, "with_audio": True},
        "d0": {"prompt_extra": format_d0_report(item["gamaka_type"]), "with_audio": False},
        "d1": {"prompt_extra": format_d1_report(shape_desc), "with_audio": False},
        "d2": {"prompt_extra": format_d2_report(shape_desc, item["raga"]), "with_audio": False},
    }


QUESTION_TYPE = "What gamaka (ornament) type is being performed here?"
QUESTION_CONVENTIONAL = ("What gamaka (ornament) type is being performed here, and is it the "
                        "conventional gamaka for this raga and svara?")


def _validate_item(item: dict) -> list[str]:
    """Sanity warnings (not hard failures -- a deliberate taxonomy choice
    shouldn't be blocked) for a filled-in template item."""
    warnings = []
    if not item.get("gamaka_type"):
        warnings.append(f"{item.get('item_id')}: gamaka_type is empty")
    elif item["gamaka_type"] not in GAMAKA_TYPE_VOCAB:
        warnings.append(f"{item.get('item_id')}: gamaka_type {item['gamaka_type']!r} not in "
                        f"GAMAKA_TYPE_VOCAB (fine if deliberate -- just confirm it's not a typo)")
    if not item.get("raga"):
        warnings.append(f"{item.get('item_id')}: raga is empty")
    if not item.get("audio_path"):
        warnings.append(f"{item.get('item_id')}: audio_path is empty")
    sw = item.get("section_window")
    if not sw or len(sw) != 2 or sw[1] <= sw[0]:
        warnings.append(f"{item.get('item_id')}: section_window {sw!r} looks wrong "
                        "(expected [start, end] with end > start)")
    return warnings


def _selftest():
    """Pure logic only: contour-shape description, report formatting,
    item validation. No real audio/compIAM needed."""
    import numpy as np

    t = np.linspace(0, 1.0, 50)
    oscillating = 50 * np.sin(2 * np.pi * 3 * t)  # 3 cycles, 50-cent amplitude, no drift
    desc = describe_contour_shape(t, oscillating)
    assert "amplitude ~" in desc and "cents" in desc
    assert "no net drift" in desc
    assert "kampita" not in desc.lower() and "jaru" not in desc.lower(), (
        "depth-1 description must never leak a gamaka type name")
    print("[selftest] describe_contour_shape (oscillating, no drift): OK ->", desc)

    rising = np.linspace(0, 150, 50)  # monotonic rise, no oscillation
    desc2 = describe_contour_shape(t, rising)
    assert "upward drift" in desc2
    print("[selftest] describe_contour_shape (monotonic rise): OK ->", desc2)

    d0 = format_d0_report("kampita")
    d1 = format_d1_report(desc)
    d2 = format_d2_report(desc, "Kalyani")
    assert d0 == "gamaka_type: kampita"
    assert "kampita" not in d1
    assert "Kalyani" in d2 and "kampita" not in d2
    print("[selftest] d0/d1/d2 report formatting (d1/d2 withhold the type): OK")

    good_item = {"item_id": "g1", "gamaka_type": "kampita", "raga": "Kalyani",
                "audio_path": "x.wav", "section_window": [1.0, 2.0]}
    assert _validate_item(good_item) == []
    bad_item = {"item_id": "g2", "gamaka_type": "", "raga": "", "audio_path": "",
               "section_window": [2.0, 1.0]}
    warnings = _validate_item(bad_item)
    assert len(warnings) == 4, warnings
    print("[selftest] _validate_item catches empty fields and a backwards window: OK")

    print("[selftest] ALL GAMAKA CHECKS PASSED (build_item_conditions itself needs real audio "
          "+ compIAM, AND the ~24 hand-authored items, which don't exist yet -- see module "
          "docstring)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--write-template", metavar="PATH",
                    help="write the blank authoring template YAML to PATH")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    elif a.write_template:
        write_template(Path(a.write_template))
    else:
        print(__doc__)
