#!/usr/bin/env python3
"""log_audit.py - what actually happened to every chunk, from the Slurm logs.

The output tree only shows chunks that finished. The logs show the ones that did not, and why.
For each log: which arm/chunk it was, how many designs it asked for, which pipeline steps
completed, and how it ended.

  python run/log_audit.py logs
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HDR = re.compile(r"=== (?:track=(\d+) protocol=(\S+) )?arm=(\S+) chunk=(\S+) designs=(\d+)")
STEP = re.compile(r"Step (\S+) completed successfully in ([\d.]+)s")
CANCEL = re.compile(r"CANCELLED AT (\S+)")

# Ordered so "the furthest step reached" is meaningful.
ORDER = ["design", "inverse_folding", "folding", "design_folding",
         "esmfold2_scoring", "analysis", "filtering"]


def classify(txt):
    """Why a log that never printed '=== done' stopped."""
    if "already finished:" in txt:
        return "skipped (chunk already complete)"
    if "past the plan" in txt:
        return "past the plan (array larger than chunk budget)"
    if "DUE TO TIME LIMIT" in txt:
        return "TIMEOUT (walltime)"
    if "DUE TO PREEMPTION" in txt or "PREEMPTION" in txt:
        return "PREEMPTED"
    if re.search(r"out of memory|OutOfMemoryError|CUDA out of memory", txt, re.I):
        return "CUDA OOM"
    if re.search(r"oom-kill|Killed process|exceeded memory", txt, re.I):
        return "HOST OOM (cgroup kill)"
    if CANCEL.search(txt):
        return "CANCELLED (scancel or node failure)"
    if re.search(r"^Traceback", txt, re.M):
        m = re.findall(r"^(\w+Error|\w+Exception): ?(.*)$", txt, re.M)
        return f"python exception: {m[-1][0]}: {m[-1][1][:60]}" if m else "python exception"
    if re.search(r"Error|error:", txt):
        return "error (see log)"
    return "no end marker (still running or lost)"


def main(logdir):
    runs = defaultdict(list)
    for p in sorted(Path(logdir).glob("bgx_*.out")):
        txt = p.read_text(errors="replace")
        h = HDR.search(txt)
        steps = {m.group(1): float(m.group(2)) for m in STEP.finditer(txt)}
        done = "=== done" in txt
        key = p.name.split("_")[1]            # t6 / t7 / probe / smoke / ...
        runs[key].append(dict(
            log=p.name, arm=h.group(3) if h else None, chunk=h.group(4) if h else None,
            designs=int(h.group(5)) if h else 0, steps=steps, done=done,
            reason=None if done else classify(txt),
            last=max((s for s in ORDER if s in steps), key=ORDER.index, default=None)))

    for key in ("t6", "t7", "probe"):
        rs = runs.get(key)
        if not rs:
            continue
        fin = [r for r in rs if r["done"]]
        print(f"===== {key}: {len(rs)} logs, {len(fin)} reached '=== done'")
        uniq = {(r["arm"], r["chunk"]) for r in fin if r["arm"]}
        print(f"  distinct chunks completed : {len(uniq)}")
        print(f"  designs in completed chunks: {sum(r['designs'] for r in fin)}")
        bad = [r for r in rs if not r["done"]]
        if bad:
            print(f"  logs without '=== done'   : {len(bad)}")
            for reason, n in Counter(r["reason"] for r in bad).most_common():
                print(f"      {n:>3}  {reason}")
            far = Counter(r["last"] for r in bad)
            print("    furthest pipeline step reached by those:")
            for s in ORDER + [None]:
                if s in far:
                    print(f"      {far[s]:>3}  {s or '(no step completed)'}")
        print()
    return runs


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs")
