"""Per run: first >=400N head/torso/hand(elbow_end) contact after AMP switch, relative to pelvis (LINK_BASE) first ground contact.
before/at landing (< pelvis+0.15s) = fall impact; later = post-landing. Raw per-contact force (not the filtered acceptance metric)."""
import csv, glob, sys, collections
BAD = ("LINK_TORSO_YAW", "LINK_HEAD", "LINK_ELBOW_END_L", "LINK_ELBOW_END_R")
for root in sys.argv[1:]:
    c = collections.Counter(); dts = []
    for run in sorted(glob.glob(root + "/*/*/")):
        sw = [float(r["timestamp"]) for r in csv.DictReader(open(run + "policy_switch.csv")) if r["to_mode"].strip('"') == "amp"]
        t0 = sw[0] if sw else 0.0; first = None; tp = None
        for r in csv.DictReader(open(run + "contact_data.csv")):
            b = r["body2_name"] if r["body1_name"] == "world" else r["body1_name"]
            t = float(r["timestamp"]) - t0
            if t < 0: continue
            if b == "LINK_BASE" and tp is None and float(r["force_magnitude"]) > 20: tp = t
            if b in BAD and float(r["force_magnitude"]) >= 400 and first is None: first = (t, b)
        if first is None: c["pass"] += 1; continue
        if "-v" in sys.argv[-1:] : pass
        post = tp is not None and first[0] > tp + 0.15
        c[("post-landing " if post else "fall-impact ") + first[1].replace("LINK_", "")] += 1
        if post: dts.append(first[0] - tp)
    dts.sort()
    print(root.split("/")[-2], dict(sorted(c.items())), "| post-landing delay after pelvis s: median %.2f" % dts[len(dts)//2] if dts else "")
