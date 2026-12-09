"""Print the first run dir under <batch> matching <pattern> whose pm_data has a full recording and an AMP switch."""
import csv, glob, os, sys
import numpy as np
batch, pattern = sys.argv[1], sys.argv[2]
for d in sorted(glob.glob(os.path.join(batch, pattern, "*/")), key=lambda p: int(p.rstrip('/').split('/')[-2].rsplit('-', 1)[-1])):
    try:
        a = np.load(os.path.join(d, "pm_data.npy"), mmap_mode="r")
        sw = [r for r in csv.DictReader(open(os.path.join(d, "policy_switch.csv"))) if r["to_mode"].strip('"') == "amp"]
    except Exception:
        continue
    if len(a) > 2000 and sw and float(sw[0]["timestamp"]) - a[0, 0] > 0.9:
        print(d); break
