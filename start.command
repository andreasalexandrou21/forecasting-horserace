#!/bin/sh
# Double-click in Finder to open the dashboard (Mac).
# With Chrome or Edge installed: opens as an app window, closing it stops everything.
# Otherwise: opens in your browser; close this Terminal window to stop it.
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && . .venv/bin/activate
for app in "/Applications" "$HOME/Applications"; do
  if [ -d "$app/Google Chrome.app" ] || [ -d "$app/Microsoft Edge.app" ]; then
    nohup python3 launcher.pyw >/dev/null 2>&1 &
    osascript -e 'tell application "Terminal" to close front window' >/dev/null 2>&1 &
    exit 0
  fi
done
(sleep 3 && open http://127.0.0.1:8050) &
python3 app.py
