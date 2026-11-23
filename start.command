#!/bin/sh
# Double-click in Finder to start the dashboard (Mac). Close this Terminal window to stop it.
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && . .venv/bin/activate
(sleep 3 && open http://127.0.0.1:8050) &
python3 app.py
