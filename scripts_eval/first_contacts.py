"""First ground-contact time per link after the AMP switch, and torso peak time. Usage: first_contacts.py <run_dir> ..."""
import csv, sys, collections
for run in sys.argv[1:]:
    sw = [float(r["timestamp"]) for r in csv.DictReader(open(run + "/policy_switch.csv")) if r["to_mode"].strip('"') == "amp"]
    t0 = sw[0] if sw else 0.0
    first, peak = {}, collections.defaultdict(lambda: (0.0, 0.0))
    for r in csv.DictReader(open(run + "/contact_data.csv")):
        t = float(r["timestamp"])
        if t < t0: continue
        b = r["body2_name"] if r["body1_name"] == "world" else r["body1_name"]
        f = float(r["force_magnitude"])
        if f > 20 and b not in first: first[b] = t - t0
        if f > peak[b][0]: peak[b] = (f, t - t0)
    order = sorted(first.items(), key=lambda kv: kv[1])
    tp = peak.get("LINK_TORSO_YAW", (0, 0))
    print(run.split("/")[-2], " ".join(f"{b.replace('LINK_','')}@{t:.2f}" for b, t in order[:9]), f"| torso peak {tp[0]:.0f}N @{tp[1]:.2f}")
