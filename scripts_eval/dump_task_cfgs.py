"""Dump a normalized repr of every registered task's env cfg (to diff two source trees:
PYTHONPATH=<other>/src python scripts_eval/dump_task_cfgs.py out.json)."""
import json
import re
import sys

import mjlab
import mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg

out = {"_src": mjlab.__file__}
for t in list_tasks():
  try:
    s = repr(load_env_cfg(t))
  except Exception as e:  # noqa: BLE001
    s = f"ERROR {e}"
  out[t] = re.sub(r" at 0x[0-9a-f]+", "", s)
json.dump(out, open(sys.argv[1], "w"), indent=0)
print(out["_src"], len(out) - 1, "tasks")
