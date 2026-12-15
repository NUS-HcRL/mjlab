"""Count torso ground hits >=400N after AMP switch (events separated by >0.2s). Usage: torso_slaps.py <root> -> sorted list."""
import csv, glob, os, sys, numpy as np
rows = []
for run in sorted(glob.glob(sys.argv[1] + "/*/*/")):
    try:
        sw = [float(r["timestamp"]) for r in csv.DictReader(open(run + "policy_switch.csv")) if r["to_mode"].strip('"') == "amp"]
    except FileNotFoundError: continue
    t0 = sw[0] if sw else 0.0
    ev, last = [], -9
    for r in csv.DictReader(open(run + "contact_data.csv")):
        b = r["body2_name"] if r["body1_name"] == "world" else r["body1_name"]
        if b != "LINK_TORSO_YAW": continue
        t, f = float(r["timestamp"]) - t0, float(r["force_magnitude"])
        if t < 0 or f < 400: continue
        if t - last > 0.2: ev.append([t, f])
        elif f > ev[-1][1]: ev[-1][1] = f
        last = t
    a = np.load(run + "pm_data.npy", mmap_mode="r")
    rows.append((len(ev), run.split("/")[-3], float(a[-1, 0] - t0), " ".join(f"{t:.1f}s/{f:.0f}" for t, f in ev[:12])))
for r in sorted(rows, reverse=True): print(*r[:2], f"dur={r[2]:.1f}", r[3])
