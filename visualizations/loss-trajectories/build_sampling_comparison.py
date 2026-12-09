from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


LOG_DIR = Path(
    os.environ.get("LOSS_LOG_DIR", "/tmp/loss-trajectories-20261128")
)
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMA_ALPHA = 0.99
SEED_COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}


def read_losses(name: str, expect: int | None = 8000) -> list[float]:
    text = (LOG_DIR / name).read_text(errors="ignore")
    values = [
        float(value)
        for value in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)
    ]
    if expect is not None and len(values) != expect:
        raise ValueError(f"{name}: expected {expect} loss points, found {len(values)}")
    return values


def read_validation_losses(name: str, expect: int | None = 16) -> list[float]:
    text = (LOG_DIR / name).read_text(errors="ignore")
    values = [
        float(value)
        for value in re.findall(r"'eval_loss':\s*([0-9.eE+-]+)", text)
    ]
    if expect is not None and len(values) != expect:
        raise ValueError(
            f"{name}: expected {expect} validation points, found {len(values)}"
        )
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def load_arm(label: str, color: str, log_name: str, expect: int | None = 8000) -> tuple:
    values = read_losses(log_name, expect)
    steps = list(range(1, len(values) + 1))
    return label, color, steps, values, ema(values)


def plot_holdout_seed_pairs(
    *,
    title: str,
    cts_template: str,
    bf16_template: str,
    out_name: str,
    expect_train: int | None = None,
    expect_val: int | None = None,
) -> Path:
    """One subfigure per seed: the CTS arm against its same-seed BF16 twin."""
    PRECISION = (("cts", "CTS-196", "tab:green", cts_template),
                 ("bf16", "BF16", "tab:gray", bf16_template))

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 8.8), sharex=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=15)

    for col, seed in enumerate(("42", "43", "44")):
        ax_train, ax_val = axes[0][col], axes[1][col]
        ends = {}
        for _key, label, color, template in PRECISION:
            name = template.format(seed=seed)
            _l, _c, steps, values, smoothed = load_arm(label, color, name, expect_train)
            ax_train.plot(steps, values, color=color, linewidth=0.5, alpha=0.14)
            ax_train.plot(steps, smoothed, color=color, linewidth=1.7, label=label)
            ev = read_validation_losses(name, expect_val)
            esteps = [500 * (i + 1) for i in range(len(ev))]
            ax_val.plot(esteps, ev, color=color, linewidth=1.7, linestyle="--",
                        marker="o", markersize=3.5, label=label)
            ends[label] = (len(values), ev[-1], ev)
            print(f"seed {seed} {label:8s}: train {len(values)} steps, "
                  f"val end {ev[-1]:.4f} @{esteps[-1]:,}")

        n = min(v[0] for v in ends.values())
        n_val = min(len(v[2]) for v in ends.values())
        d = ends["CTS-196"][2][n_val - 1] - ends["BF16"][2][n_val - 1]
        ax_train.set_title(f"seed {seed}/{seed}", fontsize=12)
        ax_val.set_title(
            f"Δ val @{500 * n_val:,}: {d:+.4f} nats "
            f"({d / ends['BF16'][2][n_val - 1]:+.1%})", fontsize=11)
        for ax in (ax_train, ax_val):
            ax.axvline(4000, color="#999", linewidth=0.8, linestyle=(0, (2, 3)))
            if n < 8000:
                ax.axvline(n, color="#bbb", linewidth=0.8, linestyle=":")
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
            ax.legend(loc="upper right", frameon=False, fontsize=9)
        ax_train.set_yscale("log")
        ax_val.set_xlabel("step")
        ax_train.set_ylabel("total training loss")
        ax_val.set_ylabel("holdout validation loss")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = OUT_DIR / out_name
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_disjoint_with_validation(
    *,
    title: str,
    log_template: str = "disjoint_s{seed}.log",
    out_name: str = "disjoint-2va-loss-trajectories.png",
    expect_train: int | None = 8000,
    expect_val: int | None = 16,
) -> Path:
    logs = {seed: log_template.format(seed=seed) for seed in ("42", "43", "44")}
    arms = [
        load_arm(f"seed {seed}", SEED_COLORS[seed], logs[seed], expect_train)
        for seed in ("42", "43", "44")
    ]
    validation = []
    for seed in ("42", "43", "44"):
        values = read_validation_losses(logs[seed], expect_val)
        steps = [500 * (i + 1) for i in range(len(values))]
        validation.append((f"seed {seed}", SEED_COLORS[seed], steps, values))

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=15)
    ax_train, ax_validation, ax_zoom, ax_compare = axes.flat

    for label, color, steps, values, smoothed in arms:
        ax_train.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
        ax_train.plot(steps, smoothed, color=color, linewidth=1.8, label=label)
        ax_zoom.plot(
            steps[6499:8000],
            values[6499:8000],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_zoom.plot(
            steps[6499:8000],
            smoothed[6499:8000],
            color=color,
            linewidth=1.8,
            label=label,
        )
        ax_compare.plot(
            steps[499:],
            smoothed[499:],
            color=color,
            linewidth=1.8,
            label=f"{label} train EMA",
        )

    for label, color, steps, values in validation:
        ax_validation.plot(
            steps,
            values,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=4,
            label=label,
        )
        ax_compare.plot(
            steps,
            values,
            color=color,
            linewidth=1.5,
            linestyle="--",
            marker="o",
            markersize=3.5,
            label=f"{label} validation",
        )

    ax_train.set_yscale("log")
    ax_train.set_title(
        "total training loss, full run "
        "(thin = per-step, thick = EMA 0.99)",
        fontsize=12,
    )
    ax_train.legend(loc="upper right", frameon=False)

    ax_validation.set_title("holdout validation loss", fontsize=12)
    ax_validation.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(6500, 8000)
    ax_zoom.set_title("training loss, steps 6,500-8,000 (zoom)", fontsize=12)
    ax_zoom.legend(loc="lower left", frameon=False)

    ax_compare.set_title(
        "training EMA 0.99 (solid) vs validation loss (dashed), from step 500",
        fontsize=12,
    )
    ax_compare.legend(
        loc="upper right",
        frameon=False,
        ncol=2,
        fontsize=9,
    )

    for ax in axes.flat:
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
        ax.set_ylabel("loss")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = OUT_DIR / out_name
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def plot_family(title: str, prefix: str, out_name: str) -> Path:
    arms = [
        load_arm(f"seed {seed}", SEED_COLORS[seed], f"{prefix}_s{seed}.log")
        for seed in ("42", "43", "44")
    ]

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(
        1, 3, figsize=(19.5, 5.6)
    )
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=15)

    for label, color, steps, values, smoothed in arms:
        ax_full.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
        ax_full.plot(steps, smoothed, color=color, linewidth=1.8, label=label)
        ax_zoom.plot(steps[6499:8000], values[6499:8000], color=color, linewidth=0.6, alpha=0.25)
        ax_zoom.plot(steps[6499:8000], smoothed[6499:8000], color=color, linewidth=1.8, label=label)

    ax_full.set_yscale("log")
    ax_full.set_title(
        "total loss, full run (thin = per-step, thick = EMA 0.99)",
        fontsize=12,
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(6500, 8000)
    ax_zoom.set_title("total loss, steps 6,500-8,000 (zoom)", fontsize=12)
    ax_zoom.legend(loc="lower left", frameon=False)

    reference = arms[0][4]
    for label, color, steps, _values, smoothed in arms[1:]:
        ax_diff.plot(
            steps[200:],
            [value - ref for value, ref in zip(smoothed[200:], reference[200:])],
            color=color,
            linewidth=1.8,
            label=f"{label} - seed 42",
        )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    ax_diff.set_title("EMA 0.99 difference vs seed 42 (from step 200)", fontsize=12)
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom, ax_diff):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("EMA loss difference")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = OUT_DIR / out_name
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    paths = [
        plot_disjoint_with_validation(
            title=(
                "BF16 NuPlan loss trajectories · disjoint 2VA matching · "
                "8,000 steps · seeds 42 / 43 / 44\n"
                "Training loss versus 4,096-window holdout validation loss"
            ),
        ),
        plot_disjoint_with_validation(
            title=(
                "CTS-196 HiF8 NuPlan holdout arms · disjoint 2VA matching · "
                "seeds 42 / 43 / 44\n"
                "Same 4,096-window holdout as the 11-28 BF16 arms; "
                "seed 42 still training, curves stop at its last step"
            ),
            log_template="cts_holdout_s{seed}.log",
            out_name="disjoint-2va-loss-trajectories-cts-holdout.png",
            expect_train=None,
            expect_val=None,
        ),
        plot_family(
            (
                "BF16 NuPlan loss trajectories · pair sampling · "
                "8,000 steps · seeds 42 / 43 / 44\n"
                "Legacy anchor-pair sampler with fixed 768k pair set and model-seed ordering"
            ),
            "pair",
            "pair-sampling-loss-trajectories.png",
        ),
    ]
    for path in paths:
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
