FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn==23.0.0
COPY . .

# Fit every race window and horizon (and the game paths, on import) now, so the image ships a
# full .cache/ and no visitor waits for a refit.
RUN LEADERBOARD_DB=/tmp/warm.db python -c "import app; [app.cached_race(k, n, h) for k in app.RACES for h in app.HORIZONS for n in range(app.MIN_EVAL, app.MAX_EVAL + 1, 6)]"

# One process keeps a single copy of the models in memory; threads cover a class worth of visitors.
CMD gunicorn app:server --bind 0.0.0.0:${PORT:-8050} --workers 1 --threads 4 --timeout 120
