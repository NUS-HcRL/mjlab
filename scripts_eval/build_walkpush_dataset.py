"""Walk-push takeover rows + push metadata for mjlab residual-push replay.
Adds `direction` (push direction from run folder, body frame ~ world at yaw 0) and
`push_residual_s` = max(0, push_start + duration - switch_time).
Usage: build_walkpush_dataset.py <out.csv> <duration_s> <batch_dir> [...]   (run 1 skipped; switch before push skipped)"""
import sys, glob, os, re, pandas as pd
out, dur, batches = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
rows = []
for b in batches:
    job = os.path.basename(os.path.dirname(b.rstrip("/")))
    for run in sorted(glob.glob(b + "/*N-*")):
        name = os.path.basename(run)
        if not os.path.isdir(run) or name.endswith("N-1"): continue
        for f in glob.glob(run + "/*/policy_switch.csv"):
            sub = os.path.dirname(f)
            try:
                d = pd.read_csv(f)
                pt = pd.read_csv(sub + "/perturbation_data.csv", usecols=["start_time", "force_magnitude"])
            except Exception:
                continue
            d = d[(d.from_mode.str.strip('"') == "walking") & (d.to_mode.str.strip('"') == "amp")].head(1)
            pt = pt[pt.force_magnitude > 0].start_time
            if not len(d) or not len(pt): continue
            t_sw, t_push = float(d.timestamp.iloc[0]), float(pt.iloc[0])
            if t_sw < t_push: continue
            d.insert(0, "scenario", job); d.insert(1, "run_folder", name); d.insert(2, "log_path", sub)
            d["direction"] = re.match(r"([a-z_]+)-", name).group(1)
            d["push_residual_s"] = round(max(0.0, t_push + dur - t_sw), 3)
            rows.append(d)
df = pd.concat(rows, ignore_index=True)
df.to_csv(out, index=False)
print(f"{len(df)} rows -> {out}")
print(df.groupby("direction").size().to_string())
print(df.push_residual_s.describe().round(3).to_string())
