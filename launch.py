import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

root = Path(__file__).resolve().parent
url = "http://127.0.0.1:47831"

def ready():
    try:
        with urlopen(url + "/health", timeout=1) as response:
            return json.load(response).get("app") == "watch-studio"
    except (OSError, ValueError):
        return False

if not ready():
    with (root / "studio.log").open("ab") as log:
        server = subprocess.Popen([sys.executable, "-u", str(root / "studio.py")],
                                  cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                  creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(120):
        if ready():
            break
        if server.poll() is not None:
            sys.exit("Could not start Watch Studio. See studio.log.")
        time.sleep(0.5)
    else:
        sys.exit("Watch Studio is still starting. Check studio.log.")
for base in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
    chrome = Path(os.environ.get(base, "")) / "Google/Chrome/Application/chrome.exe"
    if chrome.is_file():
        subprocess.Popen([str(chrome), url])
        break
else:
    sys.exit("Chrome was not found. The studio is running at " + url)

