import json
import os
import subprocess
import sys


child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(300)"],
)
print(json.dumps({"parent": os.getpid(), "child": child.pid}), flush=True)
child.wait()
