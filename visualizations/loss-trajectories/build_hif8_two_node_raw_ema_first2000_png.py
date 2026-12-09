#!/usr/bin/env python3
"""Render raw and alpha=0.99 EMA losses for the two active pretrains as PNG."""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

import cairosvg

from build_hif8_two_node_raw_ema_first2000 import SOURCES, ema_series, read_series


OUTPUT = Path(__file__).with_name("hif8-two-node-raw-ema-first-2000.png")
SVG_OUTPUT = Path(__file__).with_name("hif8-two-node-raw-ema-first-2000.svg")
WIDTH = 1800
HEIGHT = 1200
COLORS = {"seed 42": "#2F6BFF", "seed 43": "#E0672D"}


def svg_text(x: float, y: float, text: str, size: int, **attrs: str) -> str:
    extra = " ".join(
        f'{key.replace("_", "-")}="{escape(value)}"' for key, value in attrs.items()
    )
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" {extra}>{escape(text)}</text>'


def log_ticks(lo: float, hi: float) -> list[float]:
    ticks: list[float] = []
    for exponent in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1):
        decade = 10**exponent
        for multiplier in (1, 2, 5):
            value = multiplier * decade
            if lo <= value <= hi:
                ticks.append(value)
    return ticks


def compact_tick(value: float) -> str:
    if value >= 10:
        return f"{value:g}"
    if value >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2g}"


def draw_panel(
    series: dict[str, list[tuple[int, float]]],
    *,
    x: int,
    y: int,
    width: int,
    height: int,
    title: str,
    line_width: float,
    opacity: float,
) -> str:
    left = x + 110
    right = x + width - 35
    top = y + 58
    bottom = y + height - 70
    plot_width = right - left
    plot_height = bottom - top

    values = [loss for arm in series.values() for _, loss in arm if loss > 0]
    lo, hi = min(values), max(values)
    log_lo, log_hi = math.log10(lo), math.log10(hi)
    pad = (log_hi - log_lo) * 0.04
    log_lo -= pad
    log_hi += pad

    parts = [
        svg_text(x + 32, y + 32, title, 24, font_weight="600", fill="#222222"),
        f'<rect x="{left}" y="{top}" width="{plot_width}" height="{plot_height}" '
        f'fill="#FFFFFF" stroke="#666666" stroke-width="1"/>',
    ]

    for tick in log_ticks(10**log_lo, 10**log_hi):
        py = bottom - (math.log10(tick) - log_lo) / (log_hi - log_lo) * plot_height
        parts.append(
            f'<line x1="{left}" y1="{py:.1f}" x2="{right}" y2="{py:.1f}" '
            f'stroke="#E3E3E3" stroke-width="1"/>'
        )
        parts.append(
            svg_text(
                left - 14,
                py + 5,
                compact_tick(tick),
                15,
                fill="#555555",
                text_anchor="end",
            )
        )

    for tick in range(0, 2001, 200):
        px = left + (max(tick, 1) - 1) / 1999 * plot_width
        parts.append(
            f'<line x1="{px:.1f}" y1="{top}" x2="{px:.1f}" y2="{bottom}" '
            f'stroke="#EEEEEE" stroke-width="1"/>'
        )
        parts.append(
            svg_text(px, bottom + 27, str(tick), 15, fill="#555555", text_anchor="middle")
        )

    for arm in ("seed 42", "seed 43"):
        points = []
        for step, loss in series[arm]:
            px = left + (step - 1) / 1999 * plot_width
            py = bottom - (math.log10(loss) - log_lo) / (log_hi - log_lo) * plot_height
            points.append(f"{px:.2f},{py:.2f}")
        parts.append(
            f'<polyline fill="none" stroke="{COLORS[arm]}" stroke-width="{line_width}" '
            f'stroke-opacity="{opacity}" stroke-linejoin="round" '
            f'points="{" ".join(points)}"/>'
        )

    parts.extend(
        [
            svg_text(
                (left + right) / 2,
                bottom + 58,
                "Training step",
                17,
                fill="#333333",
                text_anchor="middle",
            ),
            svg_text(
                x + 32,
                (top + bottom) / 2,
                "Total loss (log scale)",
                17,
                fill="#333333",
                text_anchor="middle",
                transform=f"rotate(-90 {x + 32} {(top + bottom) / 2})",
            ),
        ]
    )

    legend_x = right - 175
    legend_y = top + 24
    for index, arm in enumerate(("seed 42", "seed 43")):
        ly = legend_y + index * 26
        parts.append(
            f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 30}" y2="{ly}" '
            f'stroke="{COLORS[arm]}" stroke-width="3"/>'
        )
        parts.append(svg_text(legend_x + 40, ly + 5, arm, 16, fill="#333333"))
    return "\n".join(parts)


def main() -> None:
    raw = {arm: read_series(*source) for arm, source in SOURCES.items()}
    ema = {arm: ema_series(lines, alpha=0.99) for arm, lines in raw.items()}

    top_panel = draw_panel(
        raw,
        x=30,
        y=95,
        width=WIDTH - 60,
        height=475,
        title="Raw total loss at every logged step",
        line_width=1.15,
        opacity=0.48,
    )
    bottom_panel = draw_panel(
        ema,
        x=30,
        y=610,
        width=WIDTH - 60,
        height=475,
        title="EMA total loss, alpha = 0.99",
        line_width=2.8,
        opacity=1.0,
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<rect width="100%" height="100%" fill="#FFFFFF"/>
{svg_text(45, 48, "HiF8 DTS-196 i200 disjoint-2VA pretraining, first 2,000 steps", 30, font_weight="600", fill="#1F1F1F")}
{top_panel}
{bottom_panel}
{svg_text(45, 1172, "EMA definition: EMA1 = loss1; EMAt = 0.99 x EMAt-1 + 0.01 x losst", 15, fill="#555555")}
</svg>
"""
    SVG_OUTPUT.write_text(svg, encoding="utf-8")
    cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        write_to=str(OUTPUT),
        output_width=WIDTH,
        output_height=HEIGHT,
    )
    print(OUTPUT)


if __name__ == "__main__":
    main()
