"""Generate the finite-difference example data using Python's standard library."""

import csv
from math import cos, fsum, sin, sqrt, tau
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GRID_SIZES = (16, 32, 64, 128, 256, 512)
PROFILE_SIZE = 32
ORDERS = (1, 2, 4)
METHODS = ("forward", "centered", "five_point")


def f(x):
    return sin(x) + 0.1 * sin(3 * x)


def derivative_error(x, h):
    fm2, fm1, f0, fp1, fp2 = (f(x + k * h) for k in (-2, -1, 0, 1, 2))
    derivative = cos(x) + 0.3 * cos(3 * x)
    approximations = (
        (fp1 - f0) / h,
        (fp1 - fm1) / (2 * h),
        (fm2 - 8 * fm1 + 8 * fp1 - fp2) / (12 * h),
    )
    return tuple(value - derivative for value in approximations)


def write_csv(filename, columns, rows):
    with (ROOT / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([f"{value:.15g}" for value in row] for row in rows)


def main():
    convergence = []
    for n in GRID_SIZES:
        h = tau / n
        errors = [derivative_error(i * h, h) for i in range(n)]
        rmse = tuple(sqrt(fsum(e * e for e in series) / n) for series in zip(*errors))
        convergence.append((n, 1 / n, *rmse))
    write_csv("convergence.csv", ("n", "relative_step", *METHODS), convergence)

    h = tau / PROFILE_SIZE
    profile = []
    for i in range(PROFILE_SIZE + 1):
        x = i * h
        errors = derivative_error(x, h)
        scaled = (error / h**order for error, order in zip(errors, ORDERS))
        profile.append((x, *scaled))
    write_csv("error-profile.csv", ("x", *METHODS), profile)


if __name__ == "__main__":
    main()
