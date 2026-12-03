#!/usr/bin/env python3
"""
check_arms.py - did each BoltzGen arm really finish? how many designs? any OOM or other errors?

Reads, for every log matching the pattern you give it:
  * the log itself (pipeline steps, per-step failure counters, "Computed metrics ... X out of Y",
    OOM / traceback / time-limit messages, peak GPU memory from the [vram ...] lines),
  * the output folder named in the log's '=== out=...' line (rows in all_designs_metrics.csv,
    number of final CIFs), and
  * Slurm accounting via `sacct` (final state, exit code, peak host memory vs requested, restarts).

Usage:
    python check_arms.py "/fastscratch/$USER/boltzgen/logs/bg_pilot_*.out" --csv arm_report.csv
    python check_arms.py "<pattern>" --requested 100      # when every arm asked for 100 designs
    python check_arms.py "<pattern>" --no-sacct           # logs and outputs only

Verdicts
    OK            all steps done, all designs analysed, no memory kills, Slurm says COMPLETED
    OK-WARN       outputs look complete but something needs a look (OOM kill, failed examples, odd state)
    INCOMPLETE    the run finished but fewer designs survived than were requested
    FAILED        steps missing, a traceback, no '=== done' line, or the job was cancelled / timed out
The patterns come from the logs shown in this project; if a line format differs on your cluster, adjust RX below.
"""
import argparse
import csv
import glob
import re
import shutil
import subprocess
import sys
from pathlib import Path

RX = {
    "arm": re.compile(r"^=== arm=(\S+) track=(\S+) kind=(\S+) protocol=(\S+) target_res=(\S+) tier=(\S+)", re.M),
    "out": re.compile(r"^=== out=(\S+)", re.M),
    "steps_decl": re.compile(r"^=== steps=(.*)$", re.M),
    "step_start": re.compile(r"Pipeline step (\d+) of (\d+): (\w+)"),
    "step_done": re.compile(r"✓ Step (\w+) completed successfully in ([\d.]+)s"),
    "remaining": re.compile(r"Found \d+ targets and (\d+) remaining designs"),
    "failed": re.compile(r"Number of failed (examples|structure predictions): (\d+)"),
    "analysis": re.compile(r"Computed metrics successfully for (\d+) out of (\d+)"),
    "final_total": re.compile(r"Total number of designs:\s+(\d+)"),
    "pass_filters": re.compile(r"Only (\d+) designs pass filters"),
    "done": re.compile(r"^=== done (\S+)", re.M),
    "oom": re.compile(r"Detected (\d+) oom_kill events"),
    "vram": re.compile(r"\[vram [\d:]+\]\s+(\d+) MiB,\s+(\d+) MiB"),
}
ERROR_PATTERNS = [
    ("traceback", re.compile(r"Traceback \(most recent call last\)")),
    ("CUDA out of memory", re.compile(r"CUDA out of memory|OutOfMemoryError", re.I)),
    ("killed", re.compile(r"^Killed$|\bKilled\b.*python", re.M)),
    ("time limit", re.compile(r"DUE TO TIME LIMIT|TIMEOUT", re.I)),
    ("cancelled/preempted", re.compile(r"CANCELLED|DUE TO PREEMPTION|PREEMPT", re.I)),
    ("RuntimeError", re.compile(r"RuntimeError")),
    ("FATAL", re.compile(r"\bFATAL\b")),
]


def to_gib(s):
    """'50323428K' / '48G' / '1024M' -> GiB (float) or None."""
    if not s:
        return None
    m = re.match(r"^([\d.]+)([KMGT]?)n?c?$", s.strip(), re.I)
    if not m:
        return None
    val, unit = float(m.group(1)), m.group(2).upper()
    return val / {"": 1024 ** 3, "K": 1024 ** 2, "M": 1024, "G": 1, "T": 1 / 1024}[unit]


def parse_sacct(text):
    """Parse `sacct -P -n -D --format=JobID,State,ExitCode,ReqMem,MaxRSS,Elapsed` output."""
    runs, maxrss, reqmem, state, exitcode, elapsed = 0, None, None, None, None, None
    for line in text.strip().splitlines():
        f = line.split("|")
        if len(f) < 6:
            continue
        jid, st, ec, rq, mr, el = f[:6]
        if "." not in jid:                       # the job-level row (one per run when -D is used)
            runs += 1
            state, exitcode, elapsed = st, ec, el
            reqmem = rq or reqmem
        elif jid.endswith(".batch") and mr:
            v = to_gib(mr)
            if v is not None and (maxrss is None or v > maxrss):
                maxrss = v
    return {"runs": runs, "state": state, "exit": exitcode, "reqmem": reqmem, "maxrss_gib": maxrss, "elapsed": elapsed}


def run_sacct(jobid):
    if not shutil.which("sacct"):
        return None
    try:
        out = subprocess.run(["sacct", "-j", jobid, "-D", "-P", "-n", "--format=JobID,State,ExitCode,ReqMem,MaxRSS,Elapsed"],
                             capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return None
    return parse_sacct(out)


def count_rows(path):
    try:
        with open(path, newline="") as f:
            return max(0, sum(1 for _ in csv.reader(f)) - 1)
    except OSError:
        return None


def inspect_log(path, requested, use_sacct):
    text = Path(path).read_text(errors="replace")
    r = {"log": Path(path).name}
    m = RX["arm"].search(text)
    r["arm"], r["tier"], r["kind"], r["res"] = (m.group(1), m.group(6), m.group(3), m.group(5)) if m else (Path(path).stem, "", "", "")
    m = RX["out"].search(text)
    out_dir = Path(m.group(1)) if m else None

    starts = RX["step_start"].findall(text)
    r["steps_total"] = int(starts[-1][1]) if starts else 0
    done_steps = RX["step_done"].findall(text)
    r["steps_done"] = len({s for s, _ in done_steps})
    r["minutes"] = round(sum(float(t) for _, t in done_steps) / 60, 1)

    rem = [int(x) for x in RX["remaining"].findall(text)]
    r["requested"] = requested or (max(rem) if rem else None)
    fails = [int(n) for _, n in RX["failed"].findall(text)]
    r["failed_counters"] = sum(fails)
    an = RX["analysis"].findall(text)
    r["analysed"] = int(an[-1][0]) if an else None
    r["analysis_of"] = int(an[-1][1]) if an else None
    ft = RX["final_total"].findall(text)
    r["after_dedup"] = int(ft[-1]) if ft else None
    pf = RX["pass_filters"].findall(text)
    r["pass_filters"] = int(pf[-1]) if pf else None
    r["oom_events"] = sum(int(x) for x in RX["oom"].findall(text))
    r["done_line"] = bool(RX["done"].search(text))
    vr = [int(a) for a, _ in RX["vram"].findall(text)]
    r["peak_vram_gib"] = round(max(vr) / 1024, 1) if vr else None
    r["errors"] = sorted({name for name, rx in ERROR_PATTERNS if rx.search(text)})

    r["disk_rows"] = r["final_cifs"] = None
    if out_dir and out_dir.exists():
        fr = out_dir / "final_ranked_designs"
        r["disk_rows"] = count_rows(fr / "all_designs_metrics.csv")
        cifs = list(fr.glob("final_*_designs/*.cif"))
        r["final_cifs"] = len(cifs)

    m2 = re.match(r"bg_pilot_(\d+)_(\d+)\.out$", Path(path).name) or re.match(r".*?_(\d+)_(\d+)\.out$", Path(path).name)
    r["jobid"] = f"{m2.group(1)}_{m2.group(2)}" if m2 else ""
    r["slurm"] = run_sacct(r["jobid"]) if (use_sacct and r["jobid"]) else None
    return r


def verdict(r):
    notes = []
    sl = r["slurm"] or {}
    state = (sl.get("state") or "").upper()
    failed = False
    if not r["done_line"]:
        failed = True
        notes.append("no '=== done' line")
    if r["steps_total"] and r["steps_done"] < r["steps_total"]:
        failed = True
        notes.append(f"only {r['steps_done']}/{r['steps_total']} steps finished")
    if "traceback" in r["errors"] or "CUDA out of memory" in r["errors"]:
        failed = True
        notes.append("error in log: " + ", ".join(e for e in r["errors"] if e in ("traceback", "CUDA out of memory")))
    if any(k in state for k in ("TIMEOUT", "CANCELLED", "NODE_FAIL")):
        failed = True
        notes.append(f"Slurm state {state}")
    incomplete = False
    if r["requested"]:
        got = r["analysed"] if r["analysed"] is not None else r["disk_rows"]
        if got is not None and got < r["requested"]:
            incomplete = True
            notes.append(f"{got} of {r['requested']} requested designs survived")
        if r["disk_rows"] is not None and r["analysed"] is not None and r["disk_rows"] != r["analysed"]:
            notes.append(f"disk has {r['disk_rows']} rows but analysis reported {r['analysed']}")
    warn = False
    if r["oom_events"] or "OUT_OF_MEMORY" in state:
        warn = True
        notes.append(f"OOM: {r['oom_events']} kill event(s)" + (f", Slurm {state}" if "OUT_OF_MEMORY" in state else ""))
    if r["failed_counters"]:
        warn = True
        notes.append(f"{r['failed_counters']} failed example/structure counter(s)")
    if state and state not in ("COMPLETED", "OUT_OF_MEMORY") and not failed:
        warn = True
        notes.append(f"Slurm state {state}")
    if sl.get("runs", 1) > 1:
        warn = True
        notes.append(f"ran {sl['runs']} times (restart/preemption)")
    if r["pass_filters"] == 0:
        warn = True
        notes.append("no design passed the filters")
    if r["final_cifs"] == 0:
        warn = True
        notes.append("no final CIFs on disk")
    v = "FAILED" if failed else "INCOMPLETE" if incomplete else "OK-WARN" if warn else "OK"
    return v, "; ".join(notes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pattern", help="glob for the log files (quote it)")
    ap.add_argument("--requested", type=int, help="designs requested per arm (default: inferred from the log)")
    ap.add_argument("--no-sacct", action="store_true")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    a = ap.parse_args()

    files = sorted(glob.glob(a.pattern))
    if not files:
        sys.exit(f"no files match {a.pattern!r}")
    rows = []
    for f in files:
        r = inspect_log(f, a.requested, not a.no_sacct)
        r["verdict"], r["notes"] = verdict(r)
        sl = r["slurm"] or {}
        r["slurm_state"] = sl.get("state", "")
        r["maxrss_gib"] = round(sl["maxrss_gib"], 1) if sl.get("maxrss_gib") is not None else ""
        r["reqmem"] = sl.get("reqmem", "")
        rows.append(r)

    hdr = f"{'log':<28}{'arm':<26}{'tier':<6}{'verdict':<11}{'steps':<7}{'designs':<10}{'cifs':<5}{'state':<14}{'RSS/req':<14}{'vram':<6} notes"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        steps = f"{r['steps_done']}/{r['steps_total']}"
        des = f"{r['analysed'] if r['analysed'] is not None else '?'}/{r['requested'] or '?'}"
        rss = f"{r['maxrss_gib']}/{r['reqmem']}" if r["maxrss_gib"] != "" else ""
        print(f"{r['log']:<28}{r['arm'][:25]:<26}{r['tier']:<6}{r['verdict']:<11}{steps:<7}{des:<10}"
              f"{str(r['final_cifs'] if r['final_cifs'] is not None else '-'):<5}{r['slurm_state'][:13]:<14}{rss[:13]:<14}"
              f"{str(r['peak_vram_gib'] or '-'):<6} {r['notes']}")
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    print("\nsummary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    bad = [r for r in rows if r["verdict"] in ("INCOMPLETE", "FAILED")]
    if bad:
        print("\nTo repair an INCOMPLETE arm, rerun the same command with --reuse --steps analysis filtering and more --mem;")
        print("for a FAILED arm, resubmit it with --reuse (finished steps and designs are skipped).")
    if a.csv:
        cols = ["log", "jobid", "arm", "tier", "kind", "res", "verdict", "steps_done", "steps_total", "requested", "analysed",
                "disk_rows", "final_cifs", "after_dedup", "pass_filters", "failed_counters", "oom_events", "slurm_state",
                "maxrss_gib", "reqmem", "peak_vram_gib", "minutes", "errors", "notes"]
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                r2 = dict(r)
                r2["errors"] = ";".join(r["errors"])
                w.writerow(r2)
        print("wrote", a.csv)


if __name__ == "__main__":
    main()
