"""Summarize key metrics from an rsl_rl train.log every N iterations."""
import re, sys
path = sys.argv[1]; step = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
keys = ["Mean style reward", "Mean task reward", "Mean episode length", "Mean action noise std",
        "Episode_Termination/forbidden_body_contact_force", "Episode_Termination/invalid_physics_state",
        "Episode_Termination/time_out", "Metrics/early_upper/rate", "Metrics/forbidden_contact_force/threshold_ratio_max",
        "Value function loss", "AMP pair distance"]
short = ["style", "task", "eplen", "std", "forbid", "invalid", "timeout", "early_up", "thr_max", "vloss", "ampdist"]
it = None; cur = {}; rows = {}
pat = re.compile(r"Learning iteration (\d+)/")
for line in open(path, errors="ignore"):
    m = pat.search(line)
    if m:
        it = int(m.group(1)); cur = {}; continue
    if it is None or (it % step and it < 39990): continue
    s = line.strip()
    for k in keys:
        if s.startswith(k + ":"):
            try: cur[k] = float(s.split(":")[1].split()[0])
            except ValueError: pass
    rows[it] = cur
print("iter".rjust(6), *[s.rjust(8) for s in short])
for i in sorted(rows):
    print(str(i).rjust(6), *[f"{rows[i].get(k, float('nan')):8.3f}" for k in keys])
