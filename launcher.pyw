"""Windows app launcher: no console. Opens a loading window at once, starts the server,
and exits the whole app when the window is closed. Run with pythonw (double-click works)."""

import os
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["LOCALAPPDATA"]) / "ForecastingHorserace"
DATA.mkdir(parents=True, exist_ok=True)
# pythonw has no console, so send output to a log file instead of nowhere
sys.stdout = sys.stderr = open(DATA / "launcher.log", "w", buffering=1)

EDGE = next(
    p
    for p in (
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft/Edge/Application/msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft/Edge/Application/msedge.exe",
    )
    if p.exists()
)

# A private Edge profile makes this process own the window, so wait() returns when it is closed.
window = subprocess.Popen([
    str(EDGE),
    f"--app={(HERE / 'loading.html').as_uri()}",
    f"--user-data-dir={DATA / 'edge'}",
    "--no-first-run",
    "--no-default-browser-check",
    "--window-size=1400,900",
])


def serve():
    os.chdir(HERE)
    sys.path.insert(0, str(HERE))
    from app import app  # imported here so the window shows before pandas/plotly load

    app.run()


threading.Thread(target=serve, daemon=True).start()
window.wait()
os._exit(0)  # ponytail: hard exit stops the werkzeug server thread; no shutdown hook needed
