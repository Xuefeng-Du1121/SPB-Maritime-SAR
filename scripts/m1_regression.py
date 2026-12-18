"""M1 regression report (05 sec 5, M1; anchor run also compared with the paper's stored test-phys30 episodes).

  anchor (theta 30, alpha 4, no network): test split, 50 repeats per case, as the paper's Table 3 row
  pvf-greedy (classical_policies):        test and validation, 10 repeats per case
Writes results/m1/m1_regression.json."""
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("PEVA_DATA_ROOT", "/home/ubuntu-a/data")
PAPER = pathlib.Path("/home/ubuntu-a/data/peva-phys-residual/runs/complete-paper-v4/eval/test-phys30/episodes.jsonl")
JOBS = [("anchor", "test", 50), ("pvf-greedy", "test", 10), ("pvf-greedy", "validation", 10)]
_cache = {}


def run(job):
    from sbsar.validation import m1
    policy, split, ci, rep = job
    if split not in _cache:
        _cache[split] = m1.load(split)
    pool, cases = _cache[split]
    t0 = time.time()
    err, steps, rec = m1.lockstep(pool, cases[ci], ci, rep, policy)
    return dict(policy=policy, split=split, case_index=ci, repeat=rep, mismatch=err, steps=steps, record=rec,
                wall_s=round(time.time() - t0, 1))


if __name__ == "__main__":
    from sbsar.validation import m1
    t0 = time.time()
    jobs = []
    for policy, split, reps in JOBS:
        _, cases = m1.load(split)
        jobs += [(policy, split, ci, rep) for ci in range(len(cases)) for rep in range(reps)]
    with Pool(int(os.environ.get("M1_PROCS", "3"))) as p:
        res = p.map(run, jobs, chunksize=1)
    out = dict(jobs=JOBS, episodes=len(res), mismatches=[r for r in res if r["mismatch"]],
               bit_exact=all(r["mismatch"] is None for r in res))
    paper = {(r["scenario_id"], r["repeat"]): r for r in map(json.loads, PAPER.read_text().splitlines())}
    ours = [r["record"] for r in res if r["policy"] == "anchor" and r["record"]]
    same = [paper[(r["scenario_id"], r["repeat"])]["detected_at"] == r["detected_at"]
            and paper[(r["scenario_id"], r["repeat"])]["seed"] == r["seed"] for r in ours]
    n = len(ours)
    out["paper_test_phys30"] = dict(
        source=str(PAPER), episodes=n, identical_detected_at=int(sum(same)),
        success_rate=sum(r["success_rate"] for r in ours) / max(n, 1), ttd_all=sum(r["ttd_all"] for r in ours) / max(n, 1),
        paper_success_rate=sum(r["success_rate"] for r in paper.values()) / len(paper),
        paper_ttd_all=sum(r["ttd_all"] for r in paper.values()) / len(paper))
    import numpy, torch
    out.update(runtime_s=round(time.time() - t0, 1), numpy=numpy.__version__, torch=torch.__version__)
    (ROOT / "results/m1").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/m1/m1_regression.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("episodes", "bit_exact", "paper_test_phys30", "runtime_s")}, indent=2))
    for m in out["mismatches"][:10]:
        print("MISMATCH", m["policy"], m["split"], m["case_index"], m["repeat"], m["mismatch"])