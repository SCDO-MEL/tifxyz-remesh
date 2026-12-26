import json, resource, subprocess, sys
from pathlib import Path
cases = [l for l in sys.argv[1:]]
out = {}
for c in cases:
    label = c.split("=")[0]
    p = subprocess.run([sys.executable, "benchmarks/bench.py", c], capture_output=True, text=True)
    # ru_maxrss of children is tracked by the OS; use /usr/bin/time instead
    print(label, p.returncode, p.stderr[-300:])
