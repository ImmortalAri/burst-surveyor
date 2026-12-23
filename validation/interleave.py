"""Interleave builds on identical observations using persistent Python processes."""
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def worker():
    from measure import run
    for line in sys.stdin:
        info = run(json.loads(line))
        print(json.dumps(info,allow_nan=False),flush=True)


def compare():
    roster, baseline, candidate, dest = sys.argv[1:]
    with open(roster,encoding="utf-8-sig") as f:
        inputs = random.Random(20261223).sample(list(csv.DictReader(f)),24)
    with open(dest,"x",encoding="utf-8") as log:
        children = []
        try:
            for root in (baseline,candidate):
                env = dict(os.environ, PYTHONPATH=str(Path(root).resolve()/"src"))
                children.append(subprocess.Popen([sys.executable,__file__,"--worker"],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env))
            for i,r in enumerate(inputs):
                for k in (i%2,1-i%2):
                    proc = children[k]
                    print(json.dumps(r), file=proc.stdin,flush=True)
                    info = json.loads(proc.stdout.readline())
                    info["version"] = ("baseline","candidate")[k]
                    print(json.dumps(info), file=log, flush=True)
        finally:
            for p in children:
                p.stdin.close()
                p.wait()


if __name__ == "__main__":
    worker() if sys.argv[1:] == ["--worker"] else compare()
