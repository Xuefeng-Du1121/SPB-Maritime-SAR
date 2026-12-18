"""M0.5 report: positive-detection update vs exact solutions; writes results/m05/m05_report.json."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402

from sbsar.validation import m05  # noqa: E402

t0 = time.time()
out = {"criteria": m05.CRITERIA, "linear_gaussian": [], "strip": []}
for cfg in ("deploy", "large"):
    c = m05.CRITERIA[cfg]
    for scheme in ("A", "B", "AB"):
        for S, I, R in m05.SETTINGS:
            r = m05.linear_gaussian(scheme, S, I, R, M=c["M"], trials=c["trials"])
            r["config"] = cfg
            out["linear_gaussian"].append(r)
            print(f"{cfg:6s} {scheme:2s} S={S:<5} I={I:<5} M={c['M']:<5} var_ratio={r['var_ratio_median']:.3f} "
                  f"mean_err_rms={r['mean_err_rms']:.3f} z_var={r['z_var']:.3f} cover90={r['cover90']:.3f}", flush=True)
st = m05.CRITERIA["strip"]
for rec in (False, True):
    r = m05.strip_negevidence(rec, M=st["M"], trials=st["trials"])
    out["strip"].append(r)
    print(f"strip  recompute={rec!s:5s} mean_err={r['mean_err']:+.4f} mean_abs_err={r['mean_abs_err']:.4f} "
          f"p95={r['p95_abs_err']:.4f} ess_median={r['ess_median']:.2f} ess_ok={r['ess_ok_share']:.3f} "
          f"cover90={r['cover90']:.3f}", flush=True)
out.update(runtime_s=round(time.time() - t0, 1), numpy=np.__version__)
(ROOT / "results" / "m05").mkdir(parents=True, exist_ok=True)
(ROOT / "results" / "m05" / "m05_report.json").write_text(json.dumps(out, indent=2))
print("runtime_s", out["runtime_s"])