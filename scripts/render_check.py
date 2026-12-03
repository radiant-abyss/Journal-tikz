#!/usr/bin/env python3
"""Compile one TeX figure and inspect its PDF and first-page PNG preview."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


POINTS_PER_INCH = 72
MILLIMETRES_PER_INCH = 25.4
NUMBER = r"\d+(?:\.\d+)?"
PAGE_COUNT = re.compile(r"^Pages:\s*(\d+)\s*$", re.MULTILINE)
PAGE_SIZE = re.compile(
    rf"^Page size:\s*({NUMBER})\s+x\s+({NUMBER})\s+pts\b", re.MULTILINE
)
PAGE_ROTATION = re.compile(r"^Page rot:\s*(-?\d+)\s*$", re.MULTILINE)
MISSING_CHARACTER = re.compile(r"^\s*Missing character:.*$", re.MULTILINE)
OVERFULL = re.compile(rf"^\s*Overfull \\[hv]box \(({NUMBER})pt[^\r\n]*", re.MULTILINE)
EMPTY_PLOT = re.compile(r"Package pgfplots Warning:\s*the current plot has no coordinates", re.I)
DROPPED_POINT = re.compile(r"has been dropped because it is unbounded")


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def nonnegative_number(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return number


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="standalone .tex file")
    parser.add_argument(
        "--engine", choices=("pdflatex", "xelatex", "lualatex"), default="pdflatex"
    )
    parser.add_argument(
        "--out-dir", type=Path, help="artifact directory (default: rendered next to source)"
    )
    parser.add_argument(
        "--width-mm", type=nonnegative_number, help="target PDF page width in mm"
    )
    parser.add_argument(
        "--width-tolerance-mm", type=nonnegative_number, default=0.25,
        help="maximum difference from target width (default: 0.25 mm)"
    )
    parser.add_argument(
        "--overfull-tolerance-pt", type=nonnegative_number, default=0.5,
        help="report smaller overfull boxes as warnings (default: 0.5 pt)"
    )
    parser.add_argument("--dpi", type=positive_int, default=200, help="PNG DPI (default: 200)")
    parser.add_argument("--passes", type=positive_int, default=2, help="TeX runs (default: 2)")
    parser.add_argument(
        "--timeout", type=positive_int, default=120,
        help="timeout in seconds per external command (default: 120)"
    )
    parser.add_argument("--grayscale", action="store_true", help="also render a grayscale print proof of the PDF")
    args = parser.parse_args(argv)
    args.source = args.source.resolve()
    if args.source.suffix.lower() != ".tex" or not args.source.is_file():
        parser.error(f"source must be an existing .tex file: {args.source}")
    if args.width_mm == 0:
        parser.error("--width-mm must be positive")
    args.out_dir = (args.out_dir or args.source.parent / "rendered").resolve()
    programs = {}
    for name in (args.engine, "pdfinfo", "pdftoppm"):
        executable = shutil.which(name)
        if executable is None:
            parser.error(f"required executable not found on PATH: {name}")
        programs[name] = executable
    return args, programs


def run(command, cwd, timeout, overrides=None):
    env = dict(os.environ, LC_ALL="C")
    if overrides:
        env.update(overrides)
    return subprocess.run(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def compile_figure(args, engine, work_dir, log_path, cache_dir):
    command = [
        engine,
        "-no-shell-escape",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "-file-line-error",
        f"-output-directory={work_dir}",
        "-jobname=journal-tikz",
        f"./{args.source.name}",
    ]
    build_log = work_dir / "journal-tikz.log"
    overrides = (
        {"TEXMFCACHE": cache_dir.as_posix(), "TEXMFOUTPUT": str(cache_dir)}
        if cache_dir else None
    )
    try:
        for _ in range(args.passes):
            result = run(command, args.source.parent, args.timeout, overrides)
            if result.returncode:
                if not build_log.is_file():
                    log_path.write_text(result.stdout, encoding="utf-8")
                raise RuntimeError(f"{args.engine} failed. See {log_path}")
    finally:
        if build_log.is_file():
            shutil.copyfile(build_log, log_path)
    pdf = work_dir / "journal-tikz.pdf"
    if not pdf.is_file():
        raise RuntimeError(f"{args.engine} produced no PDF. See {log_path}")
    return pdf


def read_pdf_size(pdfinfo, pdf, timeout):
    result = run([pdfinfo, "-box", str(pdf)], pdf.parent, timeout)
    if result.returncode:
        raise RuntimeError(f"pdfinfo failed: {result.stdout.strip()}")
    count = PAGE_COUNT.search(result.stdout)
    size = PAGE_SIZE.search(result.stdout)
    if count is None or size is None:
        raise RuntimeError("could not read page count and page size from pdfinfo")
    width, height = (float(value) for value in size.groups())
    rotation = PAGE_ROTATION.search(result.stdout)
    if rotation is not None and int(rotation[1]) % 180 == 90:
        width, height = height, width
    scale = MILLIMETRES_PER_INCH / POINTS_PER_INCH
    return int(count[1]), width * scale, height * scale


def inspect_log(log_path, overfull_tolerance):
    contents = log_path.read_text(encoding="utf-8", errors="replace")
    errors = []
    warnings = []
    for message in dict.fromkeys(MISSING_CHARACTER.findall(contents)):
        errors.append(message.strip())
    for match in OVERFULL.finditer(contents):
        messages = errors if float(match[1]) > overfull_tolerance else warnings
        message = match[0].strip()
        if message not in messages:
            messages.append(message)
    if "LaTeX Warning: There were undefined references." in contents:
        errors.append("unresolved references remain after the last TeX pass; check labels and legends")
    empty_count = len(EMPTY_PLOT.findall(contents))
    if empty_count:
        warnings.append(f"PGFPlots reported {empty_count} empty plot(s); check the input and axis domain")
    dropped_count = len(DROPPED_POINT.findall(contents))
    if dropped_count:
        warnings.append(f"PGFPlots reported {dropped_count} dropped coordinate(s); check missing values and log axes")
    return errors, warnings


def render_preview(pdftoppm, pdf, dpi, timeout, grayscale=False):
    prefix = pdf.parent / ("preview-gray" if grayscale else "preview")
    command = [
        pdftoppm, "-f", "1", "-l", "1", "-singlefile",
        "-cropbox", "-r", str(dpi), *(["-gray"] if grayscale else []), "-png", str(pdf), str(prefix),
    ]
    output = run(command, pdf.parent, timeout)
    preview = prefix.with_suffix(".png")
    if output.returncode or not preview.is_file():
        raise RuntimeError(f"pdftoppm failed: {output.stdout.strip()}")
    return preview


def main(argv=None):
    args, programs = parse_args(argv)
    pdf_path = args.out_dir / f"{args.source.stem}.pdf"
    png_path = args.out_dir / f"{args.source.stem}.png"
    log_path = args.out_dir / f"{args.source.stem}.log"
    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as build:
            work = build.enter_context(
                tempfile.TemporaryDirectory(prefix=".journal-tikz-", dir=args.out_dir)
            )
            work_dir = Path(work).resolve()
            if work_dir.parent != args.out_dir:
                raise RuntimeError("temporary build directory escaped the artifact directory")
            cache_dir = None
            if args.engine == "lualatex":
                # LuaTeX needs a writable font cache accepted by TeX's output path checks.
                temp_dir = Path(tempfile.gettempdir()).resolve()
                cache = build.enter_context(
                    tempfile.TemporaryDirectory(prefix="journal-tikz-fonts-", dir=temp_dir)
                )
                cache_dir = Path(cache).resolve()
                if cache_dir.parent != temp_dir:
                    raise RuntimeError("temporary font cache escaped the system temp directory")
            pdf = compile_figure(args, programs[args.engine], work_dir, log_path, cache_dir)
            shutil.copyfile(pdf, pdf_path)
            pages, width, height = read_pdf_size(programs["pdfinfo"], pdf, args.timeout)
            errors, warnings = inspect_log(log_path, args.overfull_tolerance_pt)
            if pages != 1:
                errors.append(f"expected one page, found {pages}")
            if args.width_mm is not None and abs(width - args.width_mm) > args.width_tolerance_mm:
                errors.append(
                    f"page width {width:.3f} mm differs from target {args.width_mm:.3f} mm "
                    f"by more than {args.width_tolerance_mm:.3f} mm"
                )
            preview = render_preview(programs["pdftoppm"], pdf, args.dpi, args.timeout)
            shutil.copyfile(preview, png_path)
            if args.grayscale:
                gray = render_preview(programs["pdftoppm"], pdf, args.dpi, args.timeout, grayscale=True)
                gray_path = args.out_dir / f"{args.source.stem}-gray.png"
                shutil.copyfile(gray, gray_path)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    print(f"PDF: {pdf_path}")
    print(f"PNG (page 1, {args.dpi} DPI): {png_path}")
    if args.grayscale:
        print(f"Grayscale print proof: {gray_path}")
    print(f"TeX log: {log_path}")
    print(f"Pages: {pages}; page size: {width:.3f} x {height:.3f} mm")
    for message in warnings:
        print(f"warning: {message}", file=sys.stderr)
    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    if not sys.stderr.isatty():
        sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
