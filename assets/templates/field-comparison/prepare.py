"""Prepare a complete rectilinear grid for figure.tex (Python standard library).

Run in the figure directory: python prepare.py --demo OR python prepare.py input.csv
CSV columns: x,y,method_a,method_b. Both results are signed errors in the same units.
Rows may be unordered, and physical coordinates may be unevenly spaced. Each (x,y)
must occur exactly once. The surface interpolates between adjacent samples.
"""
import argparse
import csv
import math
from pathlib import Path


FIELDS = ("x", "y", "method_a", "method_b")


def demo():
    """Compute two second-order estimates of df/dx minus the exact derivative."""
    pi = math.pi
    step = 0.12

    def field(x, y):
        return (math.sin(pi * (x + 0.35 * y)) * math.cos(0.7 * pi * y)
                + 0.2 * math.cos(2 * pi * x - 0.5 * pi * y))

    # The analytic function extends past the panel boundary for the FD stencil.
    for j in range(25):
        y = -0.75 + 1.5 * j / 24
        for i in range(33):
            x = -1 + 2 * i / 32
            exact = (pi * math.cos(pi * (x + 0.35 * y)) * math.cos(0.7 * pi * y)
                     - 0.4 * pi * math.sin(2 * pi * x - 0.5 * pi * y))
            centered = (field(x + step, y) - field(x - step, y)) / (2 * step)
            forward = (-3 * field(x, y) + 4 * field(x + step, y)
                       - field(x + 2 * step, y)) / (2 * step)
            yield x, y, centered - exact, forward - exact


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f"expected the columns {', '.join(FIELDS)}")
        for row in reader:
            try:
                yield tuple(float(row[key]) for key in FIELDS)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid number at CSV line {reader.line_num}") from exc


def prepare(rows):
    grid = {}
    for x, y, a, b in rows:
        if not all(math.isfinite(v) for v in (x, y, a, b)):
            raise ValueError("all samples must have finite coordinates and signed errors")
        if (x, y) in grid:
            raise ValueError(f"duplicate grid point {(x, y)}")
        grid[x, y] = a, b
    xs = sorted({x for x, y in grid})
    ys = sorted({y for x, y in grid})
    if len(xs) < 2 or len(ys) < 2 or len(grid) != len(xs) * len(ys):
        raise ValueError("expected a complete rectilinear grid with at least two x and y values")

    limit = max(abs(v) for errors in grid.values() for v in errors)
    # A constant zero field uses the neutral colour and a single labelled zero.
    bound = limit or 1
    with Path("field.dat").open("w", encoding="ascii") as output:
        print(" ".join((*FIELDS, "color_a", "color_b")), file=output)
        for y in ys:
            for x in xs:
                a, b = grid[x, y]
                values = x, y, a, b, a / bound, b / bound
                print(" ".join(format(v, ".17g") for v in values), file=output)
    coefficient, exponent = format(bound, ".15e").split("e")
    exponent = int(exponent)
    scientific = limit != 0 and (exponent <= -3 or exponent >= 3)
    tick_max = float(coefficient) if scientific else bound
    ticks = (-1, -0.5, 0, 0.5, 1) if limit else (0,)
    metadata = {
        "FieldCols": len(xs),
        "FieldTicks": ",".join(str(t) for t in ticks),
        "FieldTickLabels": ",".join(f"${t * tick_max:.3g}$" for t in ticks),
        "FieldMultiplier": rf" $(\times 10^{{{exponent}}})$" if scientific else "",
    }
    Path("field-meta.tex").write_text(
        "".join("\\def\\" + key + "{" + str(value) + "}\n" for key, value in metadata.items()),
        encoding="ascii")
    print(f"{len(xs)} x {len(ys)} physical grid, max absolute signed error = {limit:.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("csv", type=Path, nargs="?")
    source.add_argument("--demo", action="store_true", help="compute the analytic example")
    args = parser.parse_args()
    try:
        prepare(demo() if args.demo else read_csv(args.csv))
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
