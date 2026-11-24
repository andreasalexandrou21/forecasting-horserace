"""App launcher for Windows and Mac: no console. Opens a loading window at once, starts the
server, and exits the whole app when the window is closed. Needs Edge or Chrome.
Windows: double-click (runs with pythonw). Mac: start.command runs it."""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

MAC = sys.platform == "darwin"
HERE = Path(__file__).resolve().parent
if MAC:
    DATA = Path.home() / "Library/Application Support/ForecastingHorserace"
    BROWSERS = [
        Path(root) / app
        for root in ("/Applications", Path.home() / "Applications")
        for app in ("Google Chrome.app/Contents/MacOS/Google Chrome", "Microsoft Edge.app/Contents/MacOS/Microsoft Edge")
    ]
else:
    DATA = Path(os.environ["LOCALAPPDATA"]) / "ForecastingHorserace"
    BROWSERS = [
        Path(os.environ.get(var, "")) / "Microsoft/Edge/Application/msedge.exe"
        for var in ("ProgramFiles(x86)", "ProgramFiles")
    ]
DATA.mkdir(parents=True, exist_ok=True)
# no console, so send output to a log file instead of nowhere
sys.stdout = sys.stderr = open(DATA / "launcher.log", "w", buffering=1)

BROWSER = next(p for p in BROWSERS if p.exists())
DEBUG_PORT = 9223

# A private browser profile makes this process own the window.
window = subprocess.Popen([
    str(BROWSER),
    f"--app={(HERE / 'loading.html').as_uri()}",
    f"--user-data-dir={DATA / 'browser'}",
    "--no-first-run",
    "--no-default-browser-check",
    "--window-size=1400,900",
    *([f"--remote-debugging-port={DEBUG_PORT}"] if MAC else []),
])


def serve():
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    from app import app  # imported here so the window shows before pandas/plotly load

    app.run()


def open_pages():
    with urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json/list", timeout=2) as r:
        return [t for t in json.load(r) if t["type"] == "page"]


threading.Thread(target=serve, daemon=True).start()

if MAC:
    # Mac browsers keep running after their last window closes, so watch the window list instead.
    seen = False
    while window.poll() is None:
        try:
            pages = open_pages()
        except OSError:
            pages = None  # debug port not up yet
        if pages:
            seen = True
        elif seen and pages == []:
            window.terminate()
            break
        time.sleep(1)
else:
    window.wait()
os._exit(0)  # ponytail: hard exit stops the werkzeug server thread; no shutdown hook needed
