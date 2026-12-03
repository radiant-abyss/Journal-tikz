"""Prepare matched global/early error ratios for figure.tex (Python standard library).

From the figure directory:
  python prepare.py --demo
  python prepare.py runs.csv --candidate "Adaptive" --baseline "Fixed"
  xelatex figure.tex

CSV: case,seed,method,global_error,early_error. One row per case/seed/method.
Each selected pair must be complete, with finite nonnegative candidate errors and
strictly positive baseline errors. Other methods are ignored. Ratios stay on
shared linear axes, including genuine zeros. The demo contains synthetic data.
"""
import argparse
import csv
from collections import defaultdict
from math import ceil, isfinite
from pathlib import Path


FIELDS = ("case", "seed", "method", "global_error", "early_error")
METRICS = FIELDS[-2:]


def demo_rows():
    cases = {
        "Smooth": [(0.46, 0.50), (0.83, 0.68), (0.71, 1.21), (1.02, 0.94), (0.00, 0.70)],
        "Close modes": [(1.42, 0.80), (0.90, 1.29), (1.12, 1.18), (0.69, 0.86), (0.95, 1.00)],
        "Weak mode": [(0.29, 0.33), (0.64, 0.91), (1.04, 0.84), (0.57, 1.09), (0.74, 0.71)],
    }
    for case, pairs in cases.items():
        for seed, (x, y) in enumerate(pairs, start=1):
            global_error, early_error = 0.01 * seed, 0.035 * (1 + seed)
            yield case, seed, "Fixed", global_error, early_error
            yield case, seed, "Adaptive", x * global_error, y * early_error


def tex_name(value):
    escaped = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$",
               "&": r"\&", "#": r"\#", "_": r"\_", "%": r"\%",
               "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    # Allow natural space breaks and wrap long identifiers without overflowing a panel.
    words = []
    for word in value.split():
        step = 8 if len(word) > 18 else len(word)
        chunks = ["".join(escaped.get(char, char) for char in word[i:i+step])
                  for i in range(0, len(word), step)]
        words.append(r"\allowbreak{}".join(chunks))
    return " ".join(words)


def read_pairs(path, candidate, baseline):
    records = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            method = (row["method"] or "").strip()
            if method not in (candidate, baseline):
                continue
            key = tuple((row[col] or "").strip() for col in ("case", "seed"))
            if not all(key) or method in records[key]:
                raise ValueError(f"line {reader.line_num}: missing identifier or duplicate {key}/{method}")
            values = []
            for col in METRICS:
                try:
                    value = float(row[col])
                except (ValueError, TypeError) as error:
                    raise ValueError(f"line {reader.line_num}: {col} is not numeric") from error
                if not isfinite(value) or value < 0 or (method == baseline and value == 0):
                    rule = "positive finite denominator" if method == baseline else "finite nonnegative error"
                    raise ValueError(f"line {reader.line_num}: {key}/{method}/{col} needs a {rule}")
                values.append(value)
            records[key][method] = values
    if not records:
        raise ValueError("no rows matched the selected methods")
    groups = defaultdict(list)
    for (case, seed), pair in records.items():
        if len(pair) != 2:
            raise ValueError(f"{case}/{seed}: missing {candidate if candidate not in pair else baseline}")
        point = tuple(a / b for a, b in zip(pair[candidate], pair[baseline]))
        if not all(isfinite(v) for v in point):
            raise ValueError(f"{case}/{seed}: numerical overflow while computing a ratio")
        groups[case].append(point)
    return groups


def write_plot(groups, candidate, baseline):
    columns = ceil(len(groups) / ceil(len(groups) / 3))
    lines = [r"\def\MethodPair{" + tex_name(candidate) + " / " + tex_name(baseline) + "}",
             r"\def\GridColumns{" + str(columns) + "}"]
    for axis, i in (("X", 0), ("Y", 1)):
        high = max(1, max(p[i] for points in groups.values() for p in points))
        # The small left/bottom margin keeps exact zero observations visible.
        for suffix, value in (("Min", -0.04 * high), ("Max", 1.07 * high)):
            lines.append(f"\\def\\{axis}{suffix}{{{value:.12g}}}")
    panels = []
    for case, points in groups.items():
        coords = " ".join(f"({x:.15g},{y:.15g})" for x, y in points)
        count = sum(x < 1 and y < 1 for x, y in points)
        panels.append(r"\MetricPanel{" + tex_name(case) + f"}}{{{count}/{len(points)}}}{{{coords}}}")
        print(f"{case}: both errors strictly lower in {count}/{len(points)} pairs")
    lines.append(r"\newcommand{\MetricGrid}{\begin{tabular}{@{}" +
                 r"@{\hspace{2mm}}".join("c" for _ in range(columns)) + "@{}}")
    for start in range(0, len(panels), columns):
        group = panels[start:start+columns]
        lines.append(" & ".join(group + [""] * (columns - len(group))) + r" \\[1.1mm]")
    lines.append(r"\end{tabular}}")
    Path("metrics-data.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("csv", type=Path, nargs="?")
    inputs.add_argument("--demo", action="store_true")
    parser.add_argument("--candidate")
    parser.add_argument("--baseline")
    options = parser.parse_args()
    if options.demo:
        path = Path("demo-paired-metrics.csv")
        if not path.exists():
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(FIELDS)
                writer.writerows(demo_rows())
        candidate, baseline = "Adaptive", "Fixed"
    else:
        path = options.csv
        candidate, baseline = options.candidate, options.baseline
        if not candidate or not baseline or candidate == baseline:
            parser.error("choose two different methods with --candidate and --baseline")
    try:
        write_plot(read_pairs(path, candidate, baseline), candidate, baseline)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
