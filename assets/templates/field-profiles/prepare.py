"""Prepare aligned error fields and profiles. Run from a copy of this template."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from matplotlib.ticker import MaxNLocator
from PIL import Image

OUT = Path("field-data")
WIDTH, HEIGHT = 600, 360


def demo():
    x = np.linspace(0, 1, 121)
    t = np.r_[0.0, np.geomspace(1e-5, 1, 211)]
    pulse = np.exp(-((x[None, :] - .24 - .45 * t[:, None]) / .13) ** 2)
    wave = np.sin(np.pi * x)[None, :]
    a = (1 + 6 * np.exp(-t[:, None] / .002)) * wave * (.12 + pulse)
    b = wave * (.22 + (.45 + 1.2 * t[:, None]) * pulse)
    return x, t, a, b


def fmt(v):
    if v == 0:
        return "0"
    exp = int(np.floor(np.log10(abs(v))))
    if -2 <= exp <= 2:
        return f"{v:.4g}"
    coef = v / 10.0 ** exp
    if np.isclose(abs(coef), 1):
        return ("-" if v < 0 else "") + rf"10^{{{exp}}}"
    return rf"{coef:.2g}\!\times\!10^{{{exp}}}"


def tick_list(pos, values):
    return ",".join(rf"{p:.8f}/{{\({fmt(v)}\)}}" for p, v in zip(pos, values))


def physical_ticks(lo, hi, n=4):
    ticks = MaxNLocator(nbins=n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    return ticks[(ticks >= lo) & (ticks <= hi)]


def texture(grid, mapped_t, x, t, norm, cmap, hatch=False):
    # Pixels are centered in the displayed coordinate system; interpolate values in physical time and space.
    target_x = x[-1] - (np.arange(HEIGHT) + .5) / HEIGHT * (x[-1] - x[0])
    time_interp = np.stack([np.interp(mapped_t, t, col) for col in grid.T])
    vals = np.column_stack([np.interp(target_x, x, col) for col in time_interp.T])
    rgb = cmap(norm(vals), bytes=True)[..., :3].copy()
    if hatch:
        row, col = np.ogrid[:HEIGHT, :WIDTH]
        mask = (vals > 0) & ((row + col) % 22 < 2)
        rgb[mask] = .65 * rgb[mask] + .35 * np.array([40, 37, 42])
    return Image.fromarray(rgb)


def vertical_scale(data, allow_log):
    maximum = max(float(data.max()), 0.0)
    positive = data[data > 0]
    use_log = allow_log and positive.size == data.size and np.log10(maximum) - np.log10(positive.min()) >= 2
    if use_log:
        start = np.floor(4*np.log10(positive.min()))/4
        stop = np.ceil(4*np.log10(maximum))/4
        decades = np.arange(np.ceil(start), np.floor(stop) + 1, max(1, int(np.ceil((stop-start)/4))))
        return (np.log10(data)-start)/(stop-start), tick_list((decades-start)/(stop-start), 10.**decades)
    top = maximum if maximum else 1.
    ticks = physical_ticks(0, top, 4)
    return data/top, tick_list(ticks/top, ticks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--input", type=Path, help="NPZ with x, t, a, b; a and b are nonnegative errors [time,space]")
    parser.add_argument("--at", type=float, required=True, help="physical time for the spatial slice (nearest sampled node)")
    parser.add_argument("--log-time", action="store_true")
    parser.add_argument("--softening", type=float, help="positive asinh color scale in error units; default is linear")
    args = parser.parse_args()
    if args.demo:
        x, t, a, b = demo()
    else:
        with np.load(args.input, allow_pickle=False) as z:
            x, t, a, b = (np.asarray(z[k], dtype=float) for k in ("x", "t", "a", "b"))
    for label, axis in (("x", x), ("t", t)):
        if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
            parser.error(f"{label} must contain at least two increasing finite nodes")
    if any(v.shape != (len(t), len(x)) or not np.isfinite(v).all() or np.any(v < 0) for v in (a,b)):
        parser.error("a and b must be finite nonnegative errors of shape (len(t), len(x)); resolve missing data explicitly")
    if args.softening is not None and not (np.isfinite(args.softening) and args.softening > 0):
        parser.error("--softening must be positive and finite")
    omitted = 0
    if args.log_time:
        if t[0] < 0:
            parser.error("a logarithmic time axis requires nonnegative input times")
        keep = t > 0
        omitted = int(np.sum(~keep))
        t, a, b = t[keep], a[keep], b[keep]
    if len(t) < 2 or not t[0] <= args.at <= t[-1]:
        parser.error("choose a slice within the displayed time domain with at least two nodes")
    k = int(np.argmin(np.abs(t-args.at)))
    tt = np.log10(t) if args.log_time else t
    tn = (tt-tt[0])/(tt[-1]-tt[0])
    xn = (x-x[0])/(x[-1]-x[0])
    if args.log_time:
        decades = np.arange(np.ceil(tt[0]), np.floor(tt[-1])+1)
        tv = 10.**decades[::max(1,int(np.ceil(len(decades)/4)))]
        if len(tv) < 2:
            tv = t[[0,-1]]
    else:
        tv = physical_ticks(t[0],t[-1])
    timestamps = np.interp((np.arange(WIDTH)+.5)/WIDTH,[0,1],[tt[0],tt[-1]])
    if args.log_time:
        timestamps = 10.**timestamps
    delta = b-a
    hi, dh = float(max(a.max(),b.max())), float(np.abs(delta).max())
    palette, signed = colormaps["cividis_r"], colormaps["RdBu_r"]
    transform = (lambda v: np.arcsinh(v / args.softening)) if args.softening else np.asarray
    def normalize(v):
        return transform(v) / transform(hi) if hi else np.zeros_like(v)
    def difference(v):
        return .5+.5*transform(v)/transform(dh) if dh else np.full_like(v,.5)
    OUT.mkdir(exist_ok=True)
    for name, data in (("a",a),("b",b),("delta",delta)):
        is_delta = name == "delta"
        texture(data,timestamps,x,t,difference if is_delta else normalize,signed if is_delta else palette,is_delta).save(OUT/(name+".png"))
    ramp = np.linspace(0,1,401)[None,:]
    for name, cmap, limit, center in (("error",palette,hi,0.),("change",signed,dh,.5)):
        colors = cmap(ramp if limit else np.full_like(ramp,center),bytes=True)
        Image.fromarray(colors[...,:3]).save(OUT/(name+"-bar.png"))
    lohi = np.stack((a,b))
    integrator = getattr(np,"trapezoid",None) or np.trapz
    rms = np.sqrt(integrator(lohi**2,x,axis=-1)/(x[-1]-x[0]))
    ry, rticks = vertical_scale(rms, True)
    sy, sticks = vertical_scale(lohi[:,k,:], False)
    for j, tag in enumerate(("a","b")):
        np.savetxt(OUT/("rms-"+tag+".dat"),np.column_stack((tn,ry[j])),fmt="%.10g")
        np.savetxt(OUT/("slice-"+tag+".dat"),np.column_stack((xn,sy[j])),fmt="%.10g")
    xv=physical_ticks(x[0],x[-1],3)
    error_ticks = np.array([0.,.5,1.]) if hi else np.array([0.])
    delta_ticks = np.array([0.,.5,1.]) if dh else np.array([.5])
    def invert(p, bound):
        return args.softening*np.sinh(p*transform(bound)) if args.softening else p*bound
    tick_time = np.log10(tv) if args.log_time else tv
    meta = dict(TimeTicks=tick_list((tick_time-tt[0])/(tt[-1]-tt[0]),tv), SpaceTicks=tick_list(np.interp(xv,x,xn),xv),
                RmsTicks=rticks, CutTicks=sticks, ErrorTicks=tick_list(error_ticks,invert(error_ticks,hi)),
                ChangeTicks=tick_list(delta_ticks,invert(2*delta_ticks-1,dh)), CutPos=f"{tn[k]:.10g}",
                CutTime=fmt(t[k]), TimeScale="对数" if args.log_time else "线性")
    (OUT/"axes.tex").write_text("".join(rf"\def\{key}"+ "{"+v+"}\n" for key,v in meta.items()),encoding="utf8")
    report = dict(time_domain=[float(t[0]),float(t[-1])], zero_times_omitted=omitted,
                  slice_requested=args.at,slice_actual=float(t[k]),input_grid=[len(t),len(x)],
                  error_max=hi,difference_abs_max=dh,softening=args.softening,
                  space_rms_at_slice=rms[:,k].tolist(), positive_hatch="b > a")
    (OUT/"summary.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
