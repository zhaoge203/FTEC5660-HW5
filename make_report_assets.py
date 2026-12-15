#!/usr/bin/env python3
"""Generate the README check-score chart after a real hw5.py run.

Uses only the Python standard library. It never calls a model and never changes
history.csv, results.csv, or best_instructions.txt.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def points_for(rows: list[dict], key: str, left: float, top: float,
               width: float, height: float) -> list[tuple[float, float]]:
    points = []
    for index, row in enumerate(rows):
        x = left + (width * index / max(len(rows) - 1, 1))
        score = max(0.0, min(100.0, float(row[key])))
        y = top + height * (100.0 - score) / 100.0
        points.append((x, y))
    return points


def make_chart(history: list[dict], output: Path) -> None:
    if not history:
        raise ValueError("history.csv contains no rounds")
    width, height = 900, 500
    left, top, plot_width, plot_height = 80, 45, 760, 340
    candidate = points_for(history, "check_score", left, top,
                           plot_width, plot_height)
    incumbent = points_for(history, "best_check_score", left, top,
                           plot_width, plot_height)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="450" y="25" text-anchor="middle" font-family="Arial,sans-serif" '
        'font-size="20" font-weight="bold">Check accuracy by optimization round</text>',
    ]
    for score in (0, 25, 50, 75, 100):
        y = top + plot_height * (100 - score) / 100
        parts.append(f'<line x1="{left}" y1="{y}" x2="{left + plot_width}" y2="{y}" '
                     'stroke="#d9dee7" stroke-width="1"/>')
        parts.append(f'<text x="{left - 12}" y="{y + 5}" text-anchor="end" '
                     f'font-family="Arial,sans-serif" font-size="13">{score}%</text>')
    for points, color, score_key in ((candidate, "#2563eb", "check_score"),
                                     (incumbent, "#059669", "best_check_score")):
        coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                     'stroke-width="3" stroke-linejoin="round"/>')
        for index, (x, y) in enumerate(points):
            kept = str(history[index].get("kept", "")).lower() == "true"
            if points is candidate:
                fill = "#16a34a" if kept else "#dc2626"
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{fill}" '
                             f'stroke="{color}" stroke-width="2"/>')
            else:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
            parts.append(f'<text x="{x:.1f}" y="{max(y - 12, 42):.1f}" text-anchor="middle" '
                         f'font-family="Arial,sans-serif" font-size="12" fill="{color}">'
                         f'{float(history[index][score_key]):.1f}</text>')
    for index, row in enumerate(history):
        x = left + plot_width * index / max(len(history) - 1, 1)
        parts.append(f'<text x="{x:.1f}" y="{top + plot_height + 28}" text-anchor="middle" '
                     f'font-family="Arial,sans-serif" font-size="13">Round {row["round"]}</text>')
    parts.extend([
        f'<text x="{left + plot_width / 2}" y="435" text-anchor="middle" '
        'font-family="Arial,sans-serif" font-size="14">Optimization round</text>',
        '<text x="20" y="215" text-anchor="middle" transform="rotate(-90 20 215)" '
        'font-family="Arial,sans-serif" font-size="14">Accuracy</text>',
        '<line x1="300" y1="470" x2="330" y2="470" stroke="#2563eb" stroke-width="3"/>',
        '<text x="338" y="475" font-family="Arial,sans-serif" font-size="13">Candidate score</text>',
        '<line x1="485" y1="470" x2="515" y2="470" stroke="#059669" stroke-width="3"/>',
        '<text x="523" y="475" font-family="Arial,sans-serif" font-size="13">Best retained score</text>',
        '<text x="710" y="475" font-family="Arial,sans-serif" font-size="12" fill="#4b5563">'
        'Green point: kept; red: rejected</text>',
        '</svg>',
    ])
    output.write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=Path("history.csv"))
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--output", type=Path, default=Path("check_scores.svg"))
    args = parser.parse_args()
    with args.history.open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    make_chart(history, args.output)
    with args.results.open(encoding="utf-8", newline="") as handle:
        results = list(csv.DictReader(handle))
    correct = sum(int(row["correct"]) for row in results)
    print(f"Wrote {args.output}")
    print(f"Test score: {correct}/{len(results)} ({100 * correct / len(results):.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
