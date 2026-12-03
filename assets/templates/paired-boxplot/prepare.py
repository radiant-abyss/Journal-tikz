"""Prepare two-method, matched-object error boxes from a long CSV (standard library).

Usage: python prepare.py synthetic.csv --methods Baseline Adaptive
Required columns: object_id, budget, method, error. One finite nonnegative error
per (budget, object_id, method); the error unit is set in figure.tex. Pair within
each budget. Resolve failures or missing partners explicitly before running.
"""
import argparse
import csv
from decimal import Decimal, InvalidOperation
from math import floor, isfinite
from pathlib import Path
from statistics import mean


def quantile(ordered, fraction):
    index = (len(ordered) - 1) * fraction
    lower = floor(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (index - lower) * (ordered[upper] - ordered[lower])


def tex_label(label):
    replacements = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#",
        "$": r"\$", "%": r"\%", "&": r"\&", "_": r"\_",
        "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    }
    return "".join(replacements.get(char, char) for char in label)


def read_pairs(source, methods):
    groups = {}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        required = {"object_id", "budget", "method", "error"}
        missing = required.difference(table.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(table, start=2):
            object_id = (row["object_id"] or "").strip()
            method = (row["method"] or "").strip()
            if not object_id or method not in methods:
                raise ValueError(f"line {line}: empty object ID or unexpected method {method!r}")
            try:
                budget = Decimal(row["budget"] or "")
                error = float(row["error"] or "")
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"line {line}: invalid budget or error") from exc
            if not budget.is_finite() or not isfinite(error) or error < 0:
                raise ValueError(f"line {line}: expected finite budget and finite nonnegative error")
            pair = groups.setdefault(budget, {}).setdefault(object_id, {})
            if method in pair:
                raise ValueError(f"line {line}: duplicate {budget}/{object_id}/{method}")
            pair[method] = error
    if not groups:
        raise ValueError("input contains no observations")
    for budget, objects in groups.items():
        for object_id, pair in objects.items():
            missing = set(methods).difference(pair)
            if missing:
                raise ValueError(f"budget {budget}, object {object_id!r}: missing {', '.join(sorted(missing))}")
    return groups


def make_boxes(groups, methods):
    budgets = sorted(groups)
    positions = ",".join(str(index) for index in range(1, len(budgets) + 1))
    labels = ",".join(format(budget, "f") for budget in budgets)
    values = [error for objects in groups.values() for pair in objects.values() for error in pair.values()]
    bottom, top = min(values), max(values)
    padding = .06 * ((top - bottom) or abs(top) or 1)
    settings = [
        r"\newcommand{\FirstMethod}{" + tex_label(methods[0]) + "}",
        r"\newcommand{\SecondMethod}{" + tex_label(methods[1]) + "}",
        r"\pgfplotsset{budget ticks/.style={" +
        f"xtick={{{positions}}},xticklabels={{{labels}}},xmin=.5,xmax={len(budgets) + .5},"
        f"ymin={bottom-padding:.15g},ymax={top+padding:.15g}" + "}}",
    ]
    boxes = []
    for index, budget in enumerate(budgets, start=1):
        objects = groups[budget]
        for method, style, offset in zip(methods, ("first box", "second box"), (-.2, .2)):
            values = sorted(pair[method] for pair in objects.values())
            q1, median, q3 = (quantile(values, fraction) for fraction in (.25, .5, .75))
            fence = 1.5 * (q3 - q1)
            inside = [value for value in values if q1 - fence <= value <= q3 + fence]
            low, high = inside[0], inside[-1]
            outliers = [value for value in values if value < low or value > high]
            # PGFPlots reads y from outlier coordinates and positions them at the box.
            coords = " ".join(f"(0,{value:.15g})" for value in outliers)
            x = index + offset
            fields = (style, f"{x:g}", *(f"{v:.15g}" for v in (low, q1, median, q3, high)), coords)
            boxes.append(r"\PlotBox" + "".join("{" + field + "}" for field in fields))
            boxes.append(r"\PlotMean" + f"{{{x:g}}}{{{mean(values):.15g}}}")
            print(f"{budget} / {method}: n={len(values)}, median={median:g}, "
                  f"mean={mean(values):g}, outliers={len(outliers)}")
    return "\n".join(settings + [r"\newcommand{\DrawBoxes}{%"] + boxes + ["}", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--methods", required=True, nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--out", type=Path, default=Path("boxes.tex"))
    args = parser.parse_args()
    if len(set(args.methods)) != 2:
        parser.error("choose two different methods")
    try:
        groups = read_pairs(args.csv, args.methods)
        args.out.write_text(make_boxes(groups, args.methods), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
