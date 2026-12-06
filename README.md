# Game-Agent — Kaggle Generalist Gaming Agent

One offline agent that plays 32 real-time browser games (4 public, 28 hidden)
from pixels, 10 minutes each. See **[PLAN.md](PLAN.md)** for the full analysis,
literature review, architecture and roadmap.

## Layout

| Path | What |
|---|---|
| `PLAN.md` | the plan: problem, scoring maths, literature, architecture, roadmap, risks |
| `agent/` | agent implementations (one becomes `/kaggle/working/agent.py`) |
| `tools/analyze.py` | turns a `gga.runner` run directory into reader-free metrics |

## Competition data

Not in this repo. Fetch once (~0.77 GB):

```python
import kagglehub
kagglehub.competition_download('generalist-gaming-agent')
# -> ~/.cache/kagglehub/competitions/generalist-gaming-agent
```

`kit/` is 718 MB of that and holds a **Linux** Chromium — useless on macOS and
safe to delete locally if disk is tight. Local work needs only `gga/`,
`kaggle_evaluation/`, `assets/` and `games.json` (~23 MB).

## Local loop

Requires Python >=3.11, `playwright==1.60.0` + its Chromium, `pillow`, `numpy`,
`fastapi`, `uvicorn`.

```sh
GGA=~/.cache/kagglehub/competitions/generalist-gaming-agent
cd "$GGA"
GGA_HEADLESS=1 python3 -m gga.runner --game off_line \
    --agent /path/to/Game-Agent/agent/v1_scripted.py --minutes 1
python3 /path/to/Game-Agent/tools/analyze.py "$GGA"/runs/<stamp>_<agent>
```

**Local runs report `score=None`** — `gga/readers/__init__.py` ships as
`READERS = {}`, so no game has a score reader outside the evaluation container.
Two instruments work anyway and are what `tools/analyze.py` reports:

- **reactivity** — `latency_frames`; 4 means the reply hit the next grid point
  (the best possible). Slower replies shift mass to 8, 12, 28.
- **liveness** — fraction of steps where the screen changed, and the longest
  motionless stretch. An idle agent scores 0 by construction.

Local play also uses the original game builds, without the evaluation's game
fixes and engine seeds, so treat it as a proxy: good for paired A/B direction,
never for predicting a leaderboard number.
