#!/usr/bin/env python3
"""Turn a gga.runner run directory into the metrics that matter.

    python3 tools/analyze.py <run_dir>            # every game in the run
    python3 tools/analyze.py <run_dir> --steps    # also dump a per-step timeline

Works WITHOUT score readers: reactivity (latency_frames) and liveness
(frame-identity) are both reader-free, so they give a local gradient on the
four sample games today. See PLAN.md section 5.4.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path


def load_steps(game_dir: Path) -> list[dict]:
    f = game_dir / "steps.jsonl"
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass          # a line cut short by a killed run
    return out


def summarize(game_dir: Path) -> dict:
    ep = {}
    f = game_dir / "episode.json"
    if f.exists():
        try:
            ep = json.loads(f.read_text())
        except ValueError:
            pass
    S = load_steps(game_dir)
    r = {"game": game_dir.name, "status": ep.get("status", "?"),
         "steps": len(S), "score": ep.get("score"), "raw_best": ep.get("raw_best"),
         "minutes": ep.get("minutes"), "elapsed_s": ep.get("elapsed_s")}
    r["render"] = ep.get("render_stats") or {}
    r["cadence"] = ep.get("cadence_stats") or {}
    if not S:
        return r

    lat = [s["latency_frames"] for s in S if s.get("latency_frames") is not None]
    r["lag"] = dict(sorted(collections.Counter(lat).items()))
    # 4 frames == the next grid point == perfect reactivity
    r["on_time_pct"] = 100.0 * sum(v == 4 for v in lat) / len(lat) if lat else None

    wl = [s["wall_latency_s"] for s in S if s.get("wall_latency_s") is not None]
    r["wall_latency_s"] = (min(wl), st.median(wl), max(wl)) if wl else None

    # Liveness: did the screen change between consecutive observations?
    hashes = [s.get("obs_image_sha256") for s in S]
    changed = [i for i in range(1, len(hashes))
               if hashes[i] and hashes[i] != hashes[i - 1]]
    r["frames_changed_pct"] = 100.0 * len(changed) / max(1, len(hashes) - 1)
    r["last_change_s"] = S[changed[-1]]["elapsed_s"] if changed else None
    # Longest stretch with no visual change at all, in seconds
    worst = worst_at = 0.0
    prev_i = 0
    for i in changed + [len(S) - 1]:
        gap = S[i]["elapsed_s"] - S[prev_i]["elapsed_s"]
        if gap > worst:
            worst, worst_at = gap, S[prev_i]["elapsed_s"]
        prev_i = i
    r["longest_still_s"], r["longest_still_at_s"] = worst, worst_at

    # Motion available inside one grid point (obs.frames) and across them (history)
    r["strip_distinct"] = dict(sorted(collections.Counter(
        len(set(s["frames_sha256"])) for s in S if s.get("frames_sha256")).items()))
    r["history_frames"] = dict(sorted(collections.Counter(
        s.get("history_frames", 0) for s in S).items()))
    r["tools"] = dict(collections.Counter(s.get("tool") for s in S).most_common())
    r["refused"] = sum(1 for s in S if s.get("ok") is False)
    return r


def fmt(r: dict) -> str:
    L = [f"=== {r['game']}  status={r['status']}  steps={r['steps']}"
         f"  score={r['score']}  raw_best={r['raw_best']}"]
    rs = r.get("render") or {}
    if rs:
        L.append(f"  render : speed={rs.get('speed')}  load_s={rs.get('load_s')}"
                 f"  game_s={rs.get('game_s')}  wall_capped={rs.get('wall_capped_s')}")
    if r.get("lag"):
        L.append(f"  REACTIVITY : on_time={r['on_time_pct']:.1f}%  "
                 f"latency_frames={r['lag']}   (4 = next grid point = best)")
    if r.get("wall_latency_s"):
        lo, md, hi = r["wall_latency_s"]
        L.append(f"  agent time : min={lo*1000:.1f}ms  med={md*1000:.1f}ms  "
                 f"max={hi*1000:.1f}ms   (budget ~130ms to keep lag 4)")
    if "frames_changed_pct" in r:
        L.append(f"  LIVENESS   : screen changed on {r['frames_changed_pct']:.1f}% of steps; "
                 f"longest still stretch {r['longest_still_s']:.1f}s "
                 f"(from t={r['longest_still_at_s']:.1f}s); last change t={r['last_change_s']}s")
        L.append(f"  motion     : distinct frames per 4-frame strip={r['strip_distinct']}  "
                 f"history_frames={r['history_frames']}")
    L.append(f"  tools      : {r['tools']}   refused={r['refused']}")
    cs = r.get("cadence") or {}
    if cs:
        L.append(f"  cadence    : {cs}")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--steps", action="store_true", help="dump a per-step timeline")
    a = ap.parse_args()
    if not a.run_dir.is_dir():
        sys.exit(f"{a.run_dir} is not a directory")

    games = sorted(d for d in a.run_dir.iterdir()
                   if d.is_dir() and (d / "episode.json").exists())
    if not games:                       # maybe they passed one game's directory
        if (a.run_dir / "episode.json").exists():
            games = [a.run_dir]
        else:
            sys.exit(f"no <game>/episode.json under {a.run_dir}")

    for g in games:
        r = summarize(g)
        print(fmt(r))
        if a.steps:
            for s in load_steps(g):
                print(f"    t={s['elapsed_s']:6.1f}s lag={s.get('latency_frames')} "
                      f"{s.get('tool'):9s} {json.dumps(s.get('params'))[:70]} "
                      f"meta={json.dumps(s.get('meta'))[:90]}")
        print()


if __name__ == "__main__":
    main()
