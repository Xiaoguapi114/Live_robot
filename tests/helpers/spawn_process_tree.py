import argparse
import json
import os
import signal
import subprocess
import sys


parser = argparse.ArgumentParser()
parser.add_argument("--ignore-term", action="store_true")
args = parser.parse_args()

if args.ignore_term and os.name != "nt":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

child_code = "import time; time.sleep(300)"
if args.ignore_term and os.name != "nt":
    child_code = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(300)"
    )

child = subprocess.Popen(
    [sys.executable, "-c", child_code],
)
print(json.dumps({"parent": os.getpid(), "child": child.pid}), flush=True)
child.wait()
