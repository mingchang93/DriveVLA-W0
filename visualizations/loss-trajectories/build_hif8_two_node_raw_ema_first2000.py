#!/usr/bin/env python3
"""Build raw and alpha=0.99 EMA loss charts for the two active pretrains."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path


OUTPUT = Path(__file__).with_name("hif8-two-node-raw-ema-first-2000.html")
SOURCES = {
    "seed 42": (
        "ott9-a54",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/"
        "pt_dts196_i200_disjoint2va_20261129_s42/train.log",
    ),
    "seed 43": (
        "ott9-a53",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/"
        "pt_dts196_i200_disjoint2va_20261129_s43/train.log",
    ),
}

STEP_RE = re.compile(r"(\d+)/8000")
LOSS_RE = re.compile(r"'loss':\s*([0-9.eE+\-]+)")


def read_series(host: str, path: str) -> list[tuple[int, float]]:
    text = subprocess.check_output(
        ["ssh", host, f"cat {path}"],
        text=True,
        errors="replace",
    ).replace("\r", "\n")
    current_step = 0
    values: dict[int, float] = {}
    for line in text.splitlines():
        step_match = STEP_RE.search(line)
        if step_match:
            current_step = int(step_match.group(1))
        loss_match = LOSS_RE.search(line)
        if not loss_match or current_step == 0:
            continue
        try:
            loss = float(loss_match.group(1))
        except ValueError:
            continue
        if loss == loss and abs(loss) < 1e6:
            values[current_step] = loss
    return sorted((step, value) for step, value in values.items() if step <= 2000)


def ema_series(raw: list[tuple[int, float]], alpha: float = 0.99) -> list[tuple[int, float]]:
    result: list[tuple[int, float]] = []
    current: float | None = None
    for step, loss in raw:
        current = loss if current is None else alpha * current + (1.0 - alpha) * loss
        result.append((step, current))
    return result


def chart(
    chart_id: str,
    title: str,
    rows: list[tuple[int, float]],
    description: str,
) -> dict:
    return {
        "id": chart_id,
        "title": title,
        "description": description,
        "height": 270,
        "columns": ["step", "loss"],
        "rows": [[step, round(loss, 6)] for step, loss in rows],
        "spec": {
            "type": "line",
            "x": "step",
            "y": "loss",
            "xLabel": "Training step",
            "yLabel": "Total loss (log scale)",
            "xDomain": [1, 2000],
            "yScale": "log",
            "showLegend": False,
            "startAtZero": False,
            "valueDecimals": 3,
        },
    }


def main() -> None:
    raw: dict[str, list[tuple[int, float]]] = {}
    ema: dict[str, list[tuple[int, float]]] = {}
    for arm, (host, path) in SOURCES.items():
        raw[arm] = read_series(host, path)
        ema[arm] = ema_series(raw[arm])
        print(
            f"{arm}: raw_points={len(raw[arm])}, ema_points={len(ema[arm])}, "
            f"max_step={raw[arm][-1][0]}"
        )

    raw_config = {
        "charts": [
            chart(
                "hif8-raw-s42",
                "Seed 42",
                raw["seed 42"],
                "Raw total pretraining loss at every logged step through step 2,000.",
            ),
            chart(
                "hif8-raw-s43",
                "Seed 43",
                raw["seed 43"],
                "Raw total pretraining loss at every logged step through step 2,000.",
            ),
        ]
    }
    ema_config = {
        "charts": [
            chart(
                "hif8-ema099-s42",
                "Seed 42",
                ema["seed 42"],
                "EMA total loss with alpha 0.99 and EMA at step 1 initialized to loss at step 1.",
            ),
            chart(
                "hif8-ema099-s43",
                "Seed 43",
                ema["seed 43"],
                "EMA total loss with alpha 0.99 and EMA at step 1 initialized to loss at step 1.",
            ),
        ]
    }

    html = f"""<section id="hif8-raw-first-2000" data-viz-composition>
  <h2>Raw total loss, first 2,000 steps</h2>
  <p class="text-small">Every logged training step; logarithmic loss axis.</p>
  <div data-viz-container></div>
  <script type="application/json" data-viz-chart>{json.dumps(raw_config, separators=(",", ":"))}</script>
</section>
<section id="hif8-ema099-first-2000" data-viz-composition>
  <h2>EMA total loss, alpha = 0.99</h2>
  <p class="text-small">EMA<sub>1</sub> = loss<sub>1</sub>; EMA<sub>t</sub> = 0.99 EMA<sub>t-1</sub> + 0.01 loss<sub>t</sub>.</p>
  <div data-viz-container></div>
  <script type="application/json" data-viz-chart>{json.dumps(ema_config, separators=(",", ":"))}</script>
</section>
<script type="module">
  import {{ mountChart }} from "https://persistent.oaistatic.com/plugins/visualize/charts/1.8.1/element.js";
  for (const id of ["hif8-raw-first-2000", "hif8-ema099-first-2000"]) {{
    const root = document.getElementById(id);
    const config = JSON.parse(root.querySelector("[data-viz-chart]").textContent);
    mountChart(root.querySelector("[data-viz-container]"), config);
  }}
</script>
"""
    OUTPUT.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
