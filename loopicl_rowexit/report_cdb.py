"""Summary of bench/bench_loopicl_cdb.py: per batch / pool size and arm, the geometric-mean
speed-up over the 5 datasets against plain batches (same gate, no tail cut), plain batches with the
tail cut, and every row at 8 loops; plus mean loops and agreement of exit loops with plain batches.

    python -m loopicl_rowexit.report_cdb
"""

import csv
from collections import defaultdict

import numpy as np

from . import paths

RES = paths.ROOT / "results" / "loopicl" / "cdb.csv"


def main():
    rows = list(csv.DictReader(open(RES)))
    ms = {(r["did"], int(r["size"]), r["arm"]): float(r["ms"]) for r in rows}
    gates = sorted({r["arm"][len("static_"):-3] for r in rows if r["arm"].startswith("static_") and r["arm"].endswith("_t0")})
    by = defaultdict(list)
    for r in rows:
        by[(int(r["size"]), r["arm"])].append(r)
    for g in gates:
        print(f"\n### gate {g}  (speed-up = baseline ms / arm ms, geometric mean over datasets)\n")
        print("| size | arm | ms (mean) | vs plain t0 | vs plain t0.1 | vs L8 | loops | exit agree |")
        print("|---|---|---|---|---|---|---|---|")
        for S in sorted({k[0] for k in by}):
            for arm in ("static_L8", f"static_{g}_t0", f"static_{g}_t0.1", f"cdb_{g}", f"bucket_{g}",
                        f"bucket_{g}_half", f"orig_static_{g}_t0"):
                rs = by.get((S, arm))
                if not rs:
                    continue

                def sp(base):
                    return float(np.exp(np.mean([np.log(ms[(r["did"], S, base)] / float(r["ms"])) for r in rs])))

                agree = np.nanmean([float(r["agree_with_t0"]) for r in rs])
                print(f"| {S} | {arm} | {np.mean([float(r['ms']) for r in rs]):.0f} | {sp(f'static_{g}_t0'):.2f}x | "
                      f"{sp(f'static_{g}_t0.1'):.2f}x | {sp('static_L8'):.2f}x | "
                      f"{np.mean([float(r['loops']) for r in rs]):.2f} | {'' if np.isnan(agree) else f'{agree:.3f}'} |")


if __name__ == "__main__":
    main()
