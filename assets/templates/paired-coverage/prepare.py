"""Build exact empirical CDFs and paired geometric-mean intervals for two conditions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        tab = csv.DictReader(stream)
        if not {"subject", "first", "second"}.issubset(tab.fieldnames or []):
            raise ValueError("expected subject,first,second and optionally stratum")
        rows = list(tab)
    subjects = [r["subject"].strip() for r in rows]
    if not rows or not all(subjects) or len(set(subjects)) != len(rows):
        raise ValueError("one row with a unique nonempty ID per independent paired subject is required")
    v = np.array([[float(r["first"]), float(r["second"])] for r in rows])
    if not np.isfinite(v).all() or np.any(v <= 0):
        raise ValueError("the two ratios must be finite and positive; use paired differences where a ratio is undefined")
    strata = np.array([r.get("stratum","all") for r in rows])
    if not all(s.strip() for s in strata):
        raise ValueError("a supplied stratum cannot be blank")
    return v, strata


def bootstrap(log_values, strata, draws, seed):
    rng = np.random.default_rng(seed)
    total = np.zeros((draws, 2))
    for label in sorted(set(strata)):
        members = np.flatnonzero(strata == label)
        if len(members) < 2:
            return None  # show the observed effect; there is no replication in this stratum
        chunk = max(1, min(512, 100000 // len(members)))
        for start in range(0, draws, chunk):
            count = min(chunk, draws - start)
            ids = rng.choice(members, size=(count, len(members)), replace=True)
            total[start:start+count] += log_values[ids].sum(axis=1)
    return np.exp(np.quantile(total/len(log_values), [.025,.975], axis=0))


def exact_steps(values, lo, hi):
    distinct, counts = np.unique(values, return_counts=True)
    y = 0
    out = [(lo, 0.)]
    for val, count in zip(distinct, counts):
        out.extend([(val,y), (val,y+count/len(values))])
        y += count/len(values)
    return out + [(hi,1.)]


def number(v, exact=False):
    if exact:
        text = str(float(v)).removesuffix(".0")
        if "e" in text:
            digits, power = text.split("e")
            return rf"{digits}\!\times\!10^{{{int(power)}}}"
        return text
    if .001 <= v < 1000:
        if v != 1 and float(f"{v:.3g}") == 1:
            distance = abs(v-1)
            if distance >= 1e-7:
                return f"{v:.9g}"
            return "1" + ("-" if v < 1 else "+") + number(distance)
        return f"{v:.3g}"
    digits, pow10 = f"{v:.2e}".split("e")
    return rf"{float(digits):g}\!\times\!10^{{{int(pow10)}}}"


def effect_label(v, threshold):
    bounds = np.array([1., threshold])
    if v in bounds:
        return number(v, exact=True)
    gap = float(np.min(np.abs(v-bounds)))
    if abs(v-float(f"{v:.3g}")) > gap/10:
        for digits in range(4, 16):
            rounded = float(f"{v:.{digits}g}")
            if abs(v-rounded) <= gap/10:
                return number(rounded, exact=True)
        return number(v, exact=True)
    return number(v)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--seed", type=int, default=591205)
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    if not (np.isfinite(args.threshold) and args.threshold > 0 and args.draws >= 2):
        p.error("choose a finite positive threshold and at least two bootstrap draws")
    v, strata = load(args.csv)
    n = len(v)
    lv = np.log(v)
    ci = bootstrap(lv,strata,args.draws,args.seed)
    est = np.exp(lv.mean(axis=0))
    rng = np.log10([min(v.min(),args.threshold,1.), max(v.max(),args.threshold,1.)])
    pad = max(.075, .045*(rng[1]-rng[0]))
    lo,hi = rng[0]-pad,rng[1]+pad
    def position(x):
        return (np.log10(x)-lo)/(hi-lo)
    decades = np.arange(np.floor(lo),np.ceil(hi)+1)
    candidates = [1.]
    for multiple in (1., 2., 5.):
        candidates.extend(multiple * 10.**decades)
    candidates.extend([.9, 1.1])
    tickvals = []
    for q in candidates:
        at = position(q)
        if 0 <= at <= 1 and all(abs(at-position(old)) >= .14 for old in tickvals):
            tickvals.append(q)
    tickvals.sort()
    out = Path("coverage-data")
    out.mkdir(exist_ok=True)
    meta = dict(Ticks=",".join(rf"{position(q):.9f}/{{\({number(q)}\)}}" for q in tickvals),
                Limit=f"{position(args.threshold):.9f}", Equal=f"{position(1.):.9f}",
                Target=number(args.threshold, exact=True), Subjects=str(n), IntervalOn=str(int(ci is not None)))
    summaries = []
    for i,name in enumerate(("First","Second")):
        vals = v[:,i]
        k = int((vals <= args.threshold).sum())
        curve = np.array(exact_steps(vals,10**lo,10**hi))
        np.savetxt(out/(name+".dat"),np.c_[position(curve[:,0]),curve[:,1]],fmt="%.10g")
        ci_lo,ci_hi = ci[:,i] if ci is not None else (est[i], est[i])
        for key,value in {"Mean":position(est[i]),"Lo":position(ci_lo),"Hi":position(ci_hi),"Frac":k/n}.items():
            meta[name+key]=f"{value:.9f}"
        meta[name+"Count"]=str(k)
        meta[name+"Value"]=effect_label(est[i], args.threshold)
        summaries.append(dict(n=n, at_or_below_threshold=k, tied_at_one=int((vals == 1.).sum()),
                              geometric_mean=float(est[i]), median=float(np.median(vals)),
                              percentile_95=None if ci is None else ci[:,i].tolist()))
    (out/"axes.tex").write_text("".join(r"\def"+"\\"+k+"{"+v+"}\n" for k,v in meta.items()),encoding="ascii")
    (out/"summary.json").write_text(json.dumps(dict(threshold=args.threshold,seed=args.seed,draws=args.draws,
        strata={k:int((strata==k).sum()) for k in set(strata)},series=summaries),indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
