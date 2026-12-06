"""v1: a no-model scripted agent that fixes the two failures the baseline showed.

Baseline (official template, off_line, 1 min): score 3, screen frozen for 55.0s
of 60s. It opened the game once, died at ~4.8s, and never pressed Space again.

This agent adds, with no model and no vision:
  1. RESTART FARMING   - score aggregation is max-over-run, so a dead run is a
                         free re-roll. Detect "screen has stopped changing" and
                         replay the opening ritual.
  2. NEVER IDLE        - the normalization floor is the idle score, so an idle
                         agent scores exactly 0. Always hold something.
  3. BRIEF-DRIVEN KEYS - read obs.info["controls"] for the keys this game names,
                         instead of assuming arrows.

It is deliberately blind: it is a control for the restart/liveness levers, not
a serious policy. Everything it measures is reader-free (see tools/analyze.py).
"""
from __future__ import annotations

import hashlib
import re

from gga.protocol import Action, Observation, ToolSpec

# Keys worth trying on an unknown start screen, in order of how often they work.
OPENERS = ("Space", "Enter", "click", "ArrowUp", "KeyR")
RESTART_CODES = ("reload", "relaunch")      # the harness restarted the game itself

# Movement vocabularies we can recognise in a brief, best first.
ARROWS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
WASD = ("a", "d", "w", "s")

STILL_STEPS = 6          # ~1.2 s with no visual change => probably a menu/game over
PROBE_EVERY = 3          # once stuck, probe on every Nth step (leave time to react)
HOLD_MS = 400            # how long one movement burst is held
BURST_STEPS = 2          # steps between changing direction


def _keys_from_brief(info: dict) -> tuple[str, ...]:
    """Movement keys the brief actually names; arrows if it names nothing."""
    text = f"{info.get('controls', '')} {info.get('description', '')}".lower()
    if "wasd" in text:
        return WASD + ARROWS if "arrow" in text else WASD
    if "arrow" in text:
        return ARROWS
    found = [k for k in ARROWS if k.lower() in text]
    return tuple(found) if found else ARROWS


def _openers_from_brief(info: dict) -> tuple[str, ...]:
    """Put whatever the brief says starts the game first."""
    text = f"{info.get('controls', '')} {info.get('description', '')}".lower()
    lead: list[str] = []
    if re.search(r"\bspace\b", text):
        lead.append("Space")
    if re.search(r"\benter\b|\breturn\b", text):
        lead.append("Enter")
    if "click" in text or "press play" in text or "tap" in text:
        lead.append("click")
    if re.search(r"press ['\"]?r['\"]?|press r\b", text):
        lead.append("KeyR")
    if re.search(r"any key", text):
        lead.insert(0, "Space")
    rest = [o for o in OPENERS if o not in lead]
    return tuple(lead + rest)


class Agent:
    def __init__(self) -> None:
        self._new_game(None)
        self.last_elapsed = float("inf")

    # ---------------------------------------------------------------- lifecycle
    def _new_game(self, info: dict | None) -> None:
        info = info or {}
        self.turn = 0
        self.still = 0                 # consecutive steps with an unchanged screen
        self.last_hash: str | None = None
        self.opener_i = 0              # which opener to try next
        self.probe_tick = 0
        self.dir_i = 0
        self.starts = 0                # how many times the screen came back to life
        # Credit assignment must be LAGGED: an action takes effect at the NEXT
        # grid point, so the opener responsible for motion now is the one played
        # 1-2 turns ago, not the one played this turn. Crediting the latest
        # opener made v2 lock onto Enter (which does nothing in off_line) and
        # cost 48 points of liveness. See PLAN.md section 5.6.
        self.opener_score: dict[str, int] = {}
        self.played: list[tuple[str, int]] = []   # (opener, turn played)
        self.tries_since_revive = 0
        self.openers = _openers_from_brief(info)
        self.move_keys = _keys_from_brief(info)
        self.opening = True            # in the opening ritual right now

    def _is_new_game(self, obs: Observation) -> bool:
        # Two cases, per the harness: the clock restarts, OR it stays equal with
        # no last_action because the previous game ended at its first observation.
        if obs.elapsed_s < self.last_elapsed:
            return True
        return obs.elapsed_s == self.last_elapsed and not obs.last_action

    # ------------------------------------------------------------------- action
    def _opener_action(self, tools: list[ToolSpec], info: dict) -> Action:
        # Prefer the best-scoring opener, but keep cycling while nothing has
        # scored, and abandon a favourite that stops reviving the screen.
        best = max(self.opener_score, key=self.opener_score.get, default=None)
        if best is not None and self.opener_score[best] > 0 and self.tries_since_revive < 3:
            name = best
        else:
            name = self.openers[self.opener_i % len(self.openers)]
            self.opener_i += 1
        self.played.append((name, self.turn))
        self.tries_since_revive += 1
        if name == "click":
            w = int(info.get("width") or 0) or self._vp(tools)[0]
            h = int(info.get("height") or 0) or self._vp(tools)[1]
            return Action("click", {"x": w // 2, "y": h // 2},
                          {"why": "opener", "starts": self.starts})
        return Action("press_key", {"key": name},
                      {"why": "opener", "key": name, "starts": self.starts,
                       "scores": dict(self.opener_score)})

    @staticmethod
    def _vp(tools: list[ToolSpec]) -> tuple[int, int]:
        click = next(t for t in tools if t.name == "click").parameters["properties"]
        return click["x"]["maximum"] + 1, click["y"]["maximum"] + 1

    def _move_action(self) -> Action:
        key = self.move_keys[(self.dir_i // BURST_STEPS) % len(self.move_keys)]
        self.dir_i += 1
        # duration_ms 0 holds the key until a later non-skip reply; a repeated
        # press_key would release it for a frame between presses.
        return Action("sequence",
                      {"steps": [{"keys": [key], "duration_ms": HOLD_MS}]},
                      {"why": "move", "key": key, "still": self.still})

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        info = obs.info or {}
        if self._is_new_game(obs):
            self._new_game(info)
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        # The harness restarted the game from its start: open it again.
        dropped = (obs.last_action or {}).get("dropped") or []
        if any(d.get("code") in RESTART_CODES for d in dropped):
            self.opening, self.opener_i, self.still = True, 0, 0

        # Liveness: has the screen moved since the last observation?
        h = hashlib.sha256(obs.image).hexdigest() if obs.image else None
        moved = h is not None and h != self.last_hash
        self.still = 0 if moved else self.still + 1
        self.last_hash = h

        # The screen moved: credit the opener played 1-2 turns ago (lagged).
        if moved and self.played:
            for name, turn in reversed(self.played):
                if 1 <= self.turn - turn <= 2:
                    self.opener_score[name] = self.opener_score.get(name, 0) + 1
                    self.starts += 1
                    self.tries_since_revive = 0
                    break
            self.played = [pt for pt in self.played if self.turn - pt[1] <= 2]

        # Opening ritual: one opener per step until the screen starts moving.
        if self.opening:
            if self.still == 0 and self.turn > 1:
                self.opening = False          # something happened: play
            elif self.opener_i < len(self.openers):
                return self._opener_action(tools, info)
            else:
                self.opening = False          # ran out of openers: play anyway

        # Stuck: the screen has stopped changing, so we are on a menu or a game
        # over. Replay the ritual - a dead run is a free re-roll (max over run).
        if self.still >= STILL_STEPS:
            self.probe_tick += 1
            if self.probe_tick % PROBE_EVERY == 0:
                return self._opener_action(tools, info)

        return self._move_action()
