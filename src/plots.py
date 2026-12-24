"""Draw docs/figures/overview.png from the saved results.

Left:  AP of the float model and of the same model after QAT, for every detector
       specification in Model Maker (seed 0, evaluated in memory).
Right: AP of the exported .tflite files of MOBILENET_MULTI_AVG_I384.

Usage:
    python src/plots.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "colab"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

# (float AP, AP after QAT). MULTI_AVG is read from summary.json below; the other three
# come from results/colab/seeds_and_specs.log, where V2 float AP = QAT AP / retention.
SPECS = {
    "MULTI_AVG_I384": (0.9030, 0.0021),
    "MULTI_AVG": None,
    "V2": (0.8481, 0.0536),
    "V2_I320": (0.8916, 0.1653),
}

VARIANTS = [
    ("model_fp32", "FP32"),
    ("model_float16_ptq", "Float16 PTQ"),
    ("model_int8_ptq", "INT8 PTQ"),
    ("model_int8_qat", "INT8 QAT"),
]


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=26)
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("AP50:95", color=MUTED, fontsize=9)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bdbdbd")
    ax.invert_yaxis()


def label(ax, value: float, y: float, text: str) -> None:
    ax.text(value + 0.015, y, text, va="center", fontsize=8.5, color=INK)


def main() -> None:
    summary = json.loads((RESULTS / "MOBILENET_MULTI_AVG" / "summary.json").read_text())
    specs = dict(SPECS)
    specs["MULTI_AVG"] = (summary["float"]["AP"], summary["qat"]["AP"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9))

    height = 0.34
    for i, (before, after) in enumerate(specs.values()):
        left.barh(i - height / 2 - 0.02, before, height, color=BLUE,
                  label="Float model" if i == 0 else None)
        left.barh(i + height / 2 + 0.02, after, height, color=ORANGE,
                  label="After QAT" if i == 0 else None)
        label(left, before, i - height / 2 - 0.02, f"{before:.3f}")
        label(left, after, i + height / 2 + 0.02, f"{after:.3f}")
    left.set_yticks(range(len(specs)), list(specs))
    style(left, "QAT breaks every Model Maker detector")
    left.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.99), ncols=2, frameon=False,
                fontsize=8.5, labelcolor=INK, handlelength=1, handleheight=0.8,
                borderaxespad=0)

    exported = json.loads(
        (RESULTS / "MOBILENET_MULTI_AVG_I384" / "eval_summary.json").read_text())
    names = []
    for i, (key, name) in enumerate(VARIANTS):
        ap = exported[key]["coco"]["AP"]
        right.barh(i, ap, 0.42, color=ORANGE if "qat" in key else BLUE)
        label(right, ap, i, f"{ap:.3f}")
        names.append(f"{name}\n{exported[key]['model_size_mb']:.2f} MB")
    right.set_yticks(range(len(names)), names)
    style(right, "Post-training quantization works (MULTI_AVG_I384)")

    fig.tight_layout(w_pad=3)
    out = ROOT / "docs" / "figures" / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
