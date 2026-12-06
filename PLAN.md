# Generalist Gaming Agent — Solution Plan

**Competition:** [generalist-gaming-agent](https://www.kaggle.com/competitions/generalist-gaming-agent) · Research · $50,000
**Host:** GG Agents team (Princeton PLI/CS, CMU, ETH, MSR NY, NYU, Google DeepMind) · sponsors Kaggle + Google DeepMind · [generalistgaming.org](https://generalistgaming.org/)
**Dates:** started 2026-11-23 · entry + team-merger deadline **2027-02-22** · final submission **2027-03-01**. Plan written 2026-12-06 (~12 weeks).
**Prizes:** 1st $16,000 · 2nd $12,000 · 3rd $9,000 · 4th $7,000 · 5th $6,000 — **top 5 paid**, so a top-10 finish is worth chasing, not just a win.
**Format:** notebooks-only research code competition, medals awarded. Winners must open-source under an OSI licence permitting commercial use.
**Final rank uses the better private score of up to 2 selected submissions.** (See §6 Phase 4 — pick two *diverse* configurations, not two near-identical ones.)
**Status at time of writing:** 1777 teams, 11,411 submissions. Public LB #1 = 0.588. Best public notebook = 0.399-0.415. Host starters = 0.093 (Gemma) / 0.058 (Drex).

> Source discipline: facts in §1 were read from the competition's own harness source via the Kaggle API, and **cross-checked against the official Overview, Data tab and Rules** (2026-12-06). Nothing below is community hearsay unless marked.
> **Official channels:** the forum is authoritative. The Discord is the general Kaggle server (`discord.gg/kaggle`) and is explicitly **not monitored by hosts or staff** — rules questions must go to the competition forum, never Discord.

---

## 0. Thesis

> The private leaderboard is decided by how well one agent plays **16 games it has never seen**, in real time, from pixels.
> Everything that wins there comes from (a) taking the large model **off the control path**, (b) building a **local measurement loop** on surrogate games, and (c) exploiting four things the public field currently ignores: **on-screen score feedback**, **best-of-run restart farming**, **cross-game memory**, and **score saturation on easy genres**.

Three numbers justify this:

| Measurement | Value | Source |
|---|---|---|
| Latency cost, one game (`off_line`) | **0.825** at 0 ms → **0.259** at 400 ms → **0.118** at 1250 ms | community ablation, `evgendvorkin` notebook |
| Code-as-policy vs trained model-as-policy, 170 games | **47.8%** vs **30.9%** mean progress | SIGame, [arXiv:2611.24590](https://arxiv.org/abs/2611.24590) |
| Best frontier model vs human on this exact benchmark | GPT-6.2 Astra **0.332** vs human **0.701** | [generalistgaming.org/data/results.json](https://generalistgaming.org/) |

A 125B VLM in the decision loop costs ~7x the score on a reactive game. The literature and the host's own leaderboard agree: prompting a big model per frame is a dead end. Write code; run the code.

---

## 1. Verified problem definition

All facts below were read from the competition's own files (`gga/`, `kaggle_evaluation/`, `games.json`) or the host site. Nothing here is inferred unless marked.

### 1.1 Task
One agent plays **32 real-time browser games** (HTML5/canvas/WASM — Phaser, Godot, Ebitengine, etc.), **10 minutes of game time each**, back to back, in a bundled Chromium driven by Playwright. The agent sees **only JPEG frames** and replies with **mouse + keyboard**. The game **never pauses**.

- **4 games ship publicly** as practice: `asteroid_capitalist` (Action), `blarglike` (Adventure), `cavebots` (Strategy), `off_line` (Racing). **28 stay hidden.**
- **10 genres** (official Overview). Named in the brief: platformers, shooters, puzzles, racing. The 4 sample games sit in `assets/<Genre>/`: **Action**, **Adventure**, **Strategy**, **Racing**. The remaining genres are not enumerated; plan for at least: platformer, shooter, puzzle, racing, action, adventure, strategy, plus likely rhythm/sports/card/idle/tower-defence.
- Games are selected by automatic filter → rating/genre balance → human audit. Provenance (jam games? commissioned?) is **not published**.
- The host's framing names the target capability explicitly: *"A strong agent learns the game as it plays and can adapt to ongoing changes."* In-episode learning and adaptation are the stated object of the benchmark, not a side quest — which is the mandate for Levers A, D and G in §4.3.

### 1.2 Submission contract
A Kaggle **code competition**. You submit a notebook that writes `/kaggle/working/agent.py` containing:

```python
class Agent:
    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action: ...
```

- Agent API **1.3** (`gga/protocol.py`). The gateway runs in a separate container and owns the browser, the clock, and scoring.
- **One `Agent` instance plays all 32 games in sequence.** → **cross-game memory is explicitly permitted and explicitly wanted** by the benchmark ("keeps its memory across games").
  - **New-game detection has two cases, not one.** `obs.elapsed_s` dropping is the common one; the other is `elapsed_s` *equal* to the previous game's with `obs.last_action == {}`, which happens when the previous game ended at its very first observation. The official template handles both — get this wrong and per-game state leaks across a boundary.
  - **Distinguish a harness restart from an in-game death.** `obs.last_action["dropped"]` entries with code `reload` or `relaunch` mean the *page* restarted the game from its start (≥5 s of game time lost to loading) while `elapsed_s` keeps running — so the start ritual must be replayed. Codes `input_failed` / `release_failed` are something else. This is a different event from a normal game-over, and Lever B (restart farming) depends on telling them apart.
- Any exception in `step()` degrades to `skip` for that turn — it does not kill the run.

### 1.3 Hard limits
| Limit | Value |
|---|---|
| Hardware | 1x **NVIDIA RTX Pro 6000, 96 GB** (CPU-only allowed) |
| Internet | **off**. Local model server (vLLM/SGLang on localhost) allowed |
| Startup (installs + model load + `Agent.__init__`) | **15 min** (`GGA_AGENT_LOAD_LIMIT_S=900`) |
| Per-decision deadline | **90 s** — exceeding it **ends that game** at its best score so far |
| Total run budget | **8 h** (`TOTAL_TIMEOUT_S`), inside the 9 h notebook cap. 32 x 840 s slices = 7.47 h |
| Per-game slice | 600 s episode + 240 s slack; harness stops 30 s before the slice ends |
| Submissions | **5 / day** (Rules §2a) |
| Final selection | up to **2** Final Submissions (Rules §2b); the better **private** score counts |
| External data / pretrained public models | **allowed**, if freely and publicly available |
| Private-score feedback during the competition | **none** — only public scores are visible |
| `kit/` provides offline | Playwright + Chromium (**you can play a sample game inside the notebook**) and `compressed-tensors` (4-bit weight loading) |

### 1.4 Observation (`gga.protocol.Observation`)
| Field | Content |
|---|---|
| `image` | JPEG of the grid-point frame, at viewport size (default 1600x1000; per-game overrides) |
| `elapsed_s`, `frame` | game clock / frame index |
| `info` | `width`, `height`, **`description`**, **`controls`**, `remaining_s`, `fps`(20), `grid_frames`(4), `watchdog_frames`, `max_keys`(8), `max_steps`(200). **`title`/`genre`/`game_id` only for the 4 published games** |
| `frames` | frames since the previous grid point, `(elapsed_s, jpeg)` |
| `history` | up to **8** frames evenly spread since your last observation |
| `held` | `{keys, buttons, pointer}` currently down |
| `program_left_s`, `program` | the running `sequence` program and its remaining time |
| `last_action` | `{tool, ok, error, received_frame, run_frame, wall_latency_s, frame, replaced, dropped}` — **the only channel that tells you an action was refused or lost** |

> **Critical, under-exploited:** every hidden game still supplies a natural-language **`description` (goal) and `controls` (keys)**. That is a per-game instruction manual available at runtime for all 32 games. It is also the only reliable key for routing to game-specific logic.

### 1.5 Action space (11 tools, universal)
`click`, `move`, `drag`, `scroll`, `press_key`, `hold_keys`, `key_down`, `key_up`, `wait`, **`sequence`**, `skip`.

**Timing model (the crux):**
- Game runs at **20 fps**; decision points every **4 frames = 200 ms**.
- A reply takes effect at the first grid point **after** the frame it counts as received at. A slow reply is not dropped — it is **late**. 1.25 s of thinking ⇒ acting on a world 1.4 s stale.
- **The hard number: to land on the *next* grid point your reply must reach the game within ~130 ms of the handout, round-trip transport included** (`submission/agent.py`). Miss it and you skip a grid point. No LLM meets this; a numpy controller meets it with ~125 ms to spare. **This single figure is the whole argument for Tier 0.**
- **Holding a key:** `sequence` with `{"keys": ["ArrowRight"], "duration_ms": 0}` holds it until a non-`skip` reply or the 10 s watchdog. Do **not** re-issue `press_key` each turn — the key comes up for a frame between presses, which games read as a release.
- A refused reply (bad tool/key/coords, too many keys) changes nothing and **costs no game time** beyond its wait for the grid point. Invalid actions are cheap; unserializable ones are not (they end the game).
- **`sequence`** = up to **200 timed steps (~10 s)** of complete key/button/pointer state, running **autonomously while you think**. `skip` leaves it running. A program's last state is held 10 s after it ends (watchdog), then released.

> **`sequence` is action chunking.** This maps one-to-one onto the real-time VLA literature (RTC / FutureRTC / FASTER). It is the mechanism that decouples decision rate from model latency.

### 1.6 Scoring (`gga/scoring.py`, `gga/state.py`)
- Raw metric is read from the **game's own internal state** via sha256-pinned instrumented readers, polled **every animation frame**, keeping the run's **best** value (`max` aggregation). **Never from pixels.** Tampering (admin mode, removed reader) ⇒ `unavailable` ⇒ no score.
- Per game: `normalize(value, reference, direction, floor)` = `(value − floor) / (reference − floor)`, **clamped to [0, 1]**.
  - `reference` = measured **human baseline**. `floor` = `max(organizer floor, idle score)` ⇒ **doing nothing scores exactly 0**.
- Leaderboard = **unweighted mean** over the split's games. **A game not run, crashed twice, or unreadable counts 0.**
- A crash on the host's side (game/browser) gets **one replay**; an agent fault (missed deadline, dead server) gets **none**.

### 1.7 The split (decides everything)
- **Public LB** = mean over **16** games, **including all 4 practice games**.
- **Private LB** = mean over the **other 16**, including **none** of the practice games.

---

## 2. The arithmetic of winning

Public notebooks hand the 4 practice games to hand-written pixel solvers. Those solvers read **0.248 of a possible 0.250** on the public board — and **exactly 0.000** on the private board.

Decomposing published scores (practice games ≈ 0.99 each, 4/16 of the public board):

| Entry | Public LB | Practice contribution | Implied **general** agent, per game | Expected private LB |
|---|---|---|---|---|
| Host starter (Gemma 4 31B) | 0.093 | none | ~0.09 | ~0.09 |
| Best public notebook | 0.399 | 0.248 | **(0.399x16 − 3.968)/12 = 0.201** | **~0.20** |
| LB #1 (Franzen) | 0.588 | 0.248 (assumed) | **(0.588x16 − 3.968)/12 = 0.453** | **~0.45** |
| GPT-6.2 Astra (host harness) | — | — | 0.332 | — |
| **Human** | — | — | **0.701** | — |

Two independent corroborations of that decomposition: a forum post summarizes it as *"0.38 is 0.25 of sample games plus 0.13 from games you can't open"* (implying ~0.17/game general, against my 0.20 estimate), and a **CPU-only** entry scoring the **sample games alone** reads **0.196-0.198** public — i.e. the practice-game ceiling is real and reachable with no model at all.

**The public LB distribution** (2026-12-06): 0.588, 0.505, 0.494, 0.490, 0.477, then a dense cluster from 0.448 down through 0.400 — roughly **25 teams sit above the best public notebook**. The field is tightly packed just above the public fork point, with one clear outlier at the top. Moving from 0.40 to 0.50 public means roughly doubling general-agent quality; it is not a tuning exercise.

**Independent confirmation of the latency thesis from the host's own baselines:** on the same model, *more* reasoning effort scores *worse* — GPT-6.2 Astra **medium 0.3323 vs high 0.2846**, and Sol **medium 0.3295 vs high 0.3176**. Thinking longer buys decision quality and pays for it in staleness, and the staleness wins. This is measured by the organizers, on all 32 games, with no practice-game solvers involved.

**Four consequences that drive the whole plan:**

1. **A public score of X implies a private score near `(16X − 4)/12`.** Chasing public LB with practice-game solvers is near-pure vanity. Budget *zero* effort there until the final week (then add them for free public points — they cost nothing and cannot hurt).
2. **The gap between #1 (0.45) and the public field (0.20) is 2.25x** and is entirely general-agent quality. That is the whole competition.
3. **Headroom to human is large** (0.45 → 0.701). This is not a saturated problem; there is real score left on the table.
4. **One board read is not a measurement.** Each game is 1/16 of the board, so a single game going well/badly moves it **±0.04-0.06**. Reproduction attempts of the same code read 0.316-0.361 against authors' claimed 0.339-0.399. With 5 submissions/day and ~6 h per rerun, **the Kaggle LB is unusable as a development signal.** Local measurement is not optional.

   > **Where the variance comes from — and why it is a lever, not just noise.** The host is unusually explicit: *"The games themselves are repeatable: the same actions at the same moments give the same score. Variation comes from the agent... **An agent that always gives the same reply, after the same delay, scores the same on every run.**"* Resubmitting the same notebook typically moves **0.001-0.01**.
   >
   > That is a much stronger statement than "low noise". It means **determinism is achievable and it is ours to choose.** The ~0.03-0.05 spread actually observed across reproductions is explained by *which* agents were measured: the public stack runs a coach at **temperature 0.6 with 2000 reasoning tokens**, i.e. maximally stochastic, on top of latency jitter. One forum report has the same agent going **0 to 1 on the same game** between runs.
   >
   > Two consequences, and they point the same way:
   > 1. **Measurement.** A near-deterministic agent turns one local run into the true score for that configuration. That collapses the seeds-per-config cost (see §5.3) and is worth more than any single feature — it is the difference between a real gradient and guessing.
   > 2. **Expected score.** Variance is not symmetric. A stochastic plan that sometimes fails to start a game banks a 0 on a game worth 1/16 of the board. Removing variance removes the left tail.
   >
   > Levers: greedy decoding on the actor (public stack already does this) **and on the coach** (untested — see §8), deterministic Tier-0 controllers, no wall-clock-dependent branches, and latency-stabilized chunk issuance. The honest tension: *perfect* determinism also needs a fixed reply delay, and padding replies costs score badly (0.825 → 0.118). Resolution: pin the delay in local A/B measurement runs, run as fast as possible in submission, and keep the two configurations otherwise identical.

---

## 3. Literature review

### 3.1 Code-as-policy — the primary architecture
| Work | Finding relevant here |
|---|---|
| **AutoPILOT: A Visual Agent Harness for Real-Time Gameplay** — [arXiv:2611.28202](https://arxiv.org/pdf/2611.28202), project `autopilot-harness.github.io` | A model call may emit a primitive action, an **open-loop macro**, or a **closed-loop controller** that keeps playing from the screen with no further model calls. 68.6% vs 38.3% (VISTA) real-time success on the 120 browser games of its own **AFK-Bench**; matches VISTA's final rate at **1/5 the cost**. This is the exact three-rung action hierarchy the GGA harness supports (`click` / `sequence` / written controller). Not affiliated with this competition, but the single most load-bearing paper for it — the host team's own forum links it, and the top public notebooks credit it. (Sources disagree on the author list; cited by ID.) |
| **Think Offline, Act in Real Time (SIGame)** — [arXiv:2611.24590](https://arxiv.org/abs/2611.24590), [code](https://github.com/TabibitoQZP/SIGame) | **Code-as-policy 47.80% vs model-as-policy (trained 2B) 30.90%** across 170 GameWorld tasks. Retraining weights on a single game gave only modest gains. Directly argues against fine-tuning a reactive policy as the main bet. |
| **ViCoR: Acting by Intent, Reacting by Sight** — [arXiv:2611.18723](https://arxiv.org/pdf/2611.18723), [code](https://github.com/ershiyidian/ViCoR) | Dual system: a deliberate VLM sets guidance for recurring events; a fast branch (same VLM, reasoning off) checks a **local crop with motion cues** and makes the sub-second call, and may **abstain (`NONE`)**. Claims 15.4x faster dispatch, 80.4% mean progress on 17 GameWorld tasks. The abstain mechanism and the local-crop-plus-motion input are both directly portable. |

### 3.1b AutoPILOT, read in full — the numbers that set the build order

| Harness (GPT-6.1 Sol, real time) | Overall | **Hostile real-time** |
|---|---|---|
| **AutoPILOT (full)** | **68.6** | **62.5** |
| No controller | 64.7 | 50.8 |
| **No macro** | 67.5 | **62.5** |
| No controller *and* no macro | 45.8 | 22.5 |
| VISTA baseline | 38.3 | 16.7 |

**Removing open-loop macros costs nothing on hostile real-time games (62.5 → 62.5); removing written controllers costs 11.7 points, and removing both costs 40.** Controllers sent **98% of steps** in those games. In GGA terms `sequence` *is* the macro — so **Tier 0 (written controller) outranks Lever E (chunk engineering)**, and effort should go there first. Real-time vs paused-clock gap: AutoPILOT loses 4.5 points, VISTA 17.8.

**Wake events, not a timer.** The model blocks while the controller runs and wakes only on: *handoff* (controller asks), *return* (run ended), *macro done*, *decision screen*, *scene change*, *timeout* (120 s). The public GGA field wakes its coach on a **15 s timer** — strictly worse. The scene-change spec is implementable verbatim: **≥50 % of the screen differs from ~1 s earlier, then holds still for 3 frames**; plus a static check at 10 s unchanged. In 83 % of handoffs the controller stopped within 1 s.

**Controller contract to copy:** `run(api)` with `api.observe()`, `api.act(action)`, `api.request_handoff(reason)`, `api.notify_reset(reason)`; returning ends the run and wakes the model; a new controller replaces the old. Bounds: 120 s wall, 60 s CPU, 1 GB, no network. **Validate actions in the harness, not the controller** (reject opposing directions, cap durations, allow only declared keys).

**Failure mode to design against:** failed episodes used the controller tool **more** (35 % of calls vs 20 %) — *the model thrashes, rewriting a controller when a game goes badly*. Budget controller rewrites and add hysteresis; a controller that is merely unlucky must not be replaced as if it were broken.

### 3.1c SIGame, read in full — the per-tick contract
- Policy is `(a_t, m_{t+1}) = π(o_t, m_t)`: one RGB frame plus the program's **own explicit state**, returning one action and the updated state. `state` is `None` at submission start; the program clears it when it sees a changed reset id. Submissions are **frozen** at submit time so a later edit cannot mutate a running policy.
- **Timing proof of concept:** the 2048 policy samples a 3×3 median for each of 16 cells and matches a tile palette — **5.47 ms median round trip against a 200 ms tick**. GGA's budget is ~130 ms, so Tier 0 has ~25x headroom for genuine vision work. Libraries: NumPy + OpenCV.
- *"After a slow call finishes, the next call uses the latest frame and does not replay missed observations."*
- **Diversity beats refinement:** best-of-4 independently written policies reached **65.21 PG** against 47.80 for one — and a 4-developer peer-review team did *worse* (59.82). Relevant to the two final-submission slots (§6 Phase 4).
- **A cheap start is enough:** code written from a *single initial frame* scored 32.26 PG against 32.30 from a full trajectory. The coach does not need a long warmup before writing its first controller.
- Code: [github.com/TabibitoQZP/SIGame](https://github.com/TabibitoQZP/SIGame) (`src/gpa/execution/`, `src/gpa/coding/` are the sandbox and codegen paths — worth reading before writing ours).

### 3.2 Real-time control under inference latency (robotics → `sequence`)
| Work | Transfer |
|---|---|
**Real-Time Chunking (RTC)** — [arXiv:2506.07339](https://arxiv.org/abs/2506.07339) | Treats asynchronous chunk execution as **inpainting**: compute chunk *k+1* while *k* executes, constrained to agree on the overlap. No retraining. → stitch consecutive `sequence` programs instead of replacing them abruptly. |
| **FutureRTC** — [arXiv:2607.24008](https://arxiv.org/pdf/2607.24008) | **Predict the observation at execution time** and condition on it, +~3 ms. → the correct fix for 200–400 ms staleness: aim where the target *will be*, not where it is. (`asteroid_capitalist`'s brief literally says "aim with lead".) |
| **FASTER** — [arXiv:2603.19199](https://arxiv.org/html/2603.19199v1) | Existing async methods optimize *smoothness* and neglect **reaction latency to environment change**. → chunks must be **interruptible on visual change**, not merely smooth. |
| **DEFLECT** — [arXiv:2605.19294](https://arxiv.org/pdf/2605.19294) | Preference learning over future-vs-stale observations for delay-robust policies. → relevant only if we fine-tune later. |

### 3.3 Fast/slow hierarchies
- **TaskFrame** — [arXiv:2610.40276](https://arxiv.org/pdf/2610.40276): VL planner decomposes once per task; a frame-level keyboard/mouse controller acts every step. Closest published analogue to coach+actor.
- **Ground Slow, Move Fast** (ICLR 2026): 7B VLM at ~2 Hz emitting goals; lightweight policy at ~30 Hz. Argues passing only *explicit* goals underuses the VLM — weak signal here since we cannot share hidden states across a code boundary.
- **DSADF** — [arXiv:2505.08189](https://arxiv.org/pdf/2505.08189): VLM System-2 + RL System-1 + memory, on Crafter/Housekeep; ablations say the hierarchy itself is load-bearing.

### 3.4 Benchmark context (what "hard" means here)
- **VideoGameBench** — [arXiv:2505.18134](https://arxiv.org/pdf/2505.18134): best VLM completed **0.48%** of games real-time, **1.6%** with the game paused. Latency is a major obstacle *and* reasoning over game frames is itself weak.
- **GameWorld** — [arXiv:2604.07429](https://arxiv.org/pdf/2604.07429) and **OmniGameArena** — [arXiv:2606.09826](https://arxiv.org/pdf/2606.09826): standardized multimodal game-agent evaluation; both explicitly decouple/charge inference latency. Good sources of surrogate tasks and genre taxonomy.
- **Orak** — [arXiv:2506.03610](https://arxiv.org/pdf/2506.03610): LLM agents across diverse games; useful genre-strategy priors.
- **ARC-AGI-3** — [arXiv:2603.24621](https://arxiv.org/pdf/2603.24621): nearest cousin (unseen interactive games, human-normalized score, Kaggle code comp) **but turn-based — it waits for you.** The clock is what is new here.
- **WARC / MechEval** — [arXiv:2611.12324](https://arxiv.org/abs/2611.12324), [code](https://github.com/third-intelligence/WARC): test-time-trained world model over 69 recurring mechanics in 20 ARC-AGI-3 games; >2x as many mechanics to 70% accuracy within 100 exposures. Not this benchmark, but the **mechanic-exposure framing** is the right way to think about a 10-minute budget on an unseen game.

### 3.5 Organizer lineage (what the hidden games are likely to be like)
The team behind this benchmark has a long track record in game agents: **PokeAgent Challenge** (NeurIPS 2025 competition track, [arXiv:2603.15563](https://arxiv.org/abs/2603.15563)), **PokeChamp** ([arXiv:2503.04094](https://arxiv.org/abs/2503.04094)), **FightLadder** ([arXiv:2406.02081](https://arxiv.org/abs/2406.02081)), **NetHack+**, **Odysseus** ([arXiv:2605.00347](https://arxiv.org/abs/2605.00347)), **GameDevBench** ([arXiv:2602.11103](https://arxiv.org/abs/2602.11103)), and **RecreateAAA** ([site](https://recreate-aaa.github.io/), [code](https://github.com/Recreate-AAA/Recreate-AAA)) — a pipeline that rebuilds gameplay videos as playable Three.js browser games.

RecreateAAA is an obvious suspect for the game source, **but the primary evidence says no**: the 4 public games are webpack/Phaser, GameMaker, vanilla canvas, and Go/Ebitengine WASM — **no Three.js anywhere**. The host states only that games passed an automatic filter, rating/genre balance, and a human audit. So: assume genuine third-party browser games across many engines, not generated ones.

There is **no official paper or public repo yet** ("Paper on arXiv soon"; cited as Schink et al. 2026, *Evaluating Real-Time Generalist Gaming Agents Across a Massive Number of Games*). The harness exists **only** as the Kaggle competition dataset — so pin `harness_commit` and diff it when it changes.

### 3.6 Competitor intelligence
**LB #1 is Daniel Franzen** — ARC-AGI-3 Milestone 2 author ([write-up](https://www.kaggle.com/dfranzen), [repo](https://github.com/tonghuikang/daniel-franzen-arc-agi-3), paper honorable mention, ARC Prize 2026). His published edge is **serving engineering**: prompt-cache reuse (keeping the end-of-prefill checkpoint because re-tokenization perturbs the saved token sequence), trimming history in **large blocks** so small trims don't invalidate the prefix and force expensive re-prefills, bounded concurrent admission to ease cache pressure, optimized SGLang. He also publishes the model artifacts the whole field now uses (`dfranzen/pennyroyal-v253`, the Qwen3.8-Flash-Next W4A16 + drafter pair). **Expect the top of this board to be won on systems engineering as much as on agent design.**

**The converged public stack** (from notebook metadata):
- Model: `dfranzen/intel-qwen3.8-flash-next-w4a16-autoround` + `dfranzen/albucino-qwen3-8-flash-next-drafter` (speculative decoding), served on SGLang with a prebuilt cache; `pennyroyal-v253` (6.6 GB) carries the serving wheels.
- Alternatives: host starters use `google/gemma-4-31b-it-qat-w4a16` and `nace-ai/drex-max`; `huaxuanzheng/gamescaling-9b-s3` / `2b-s3-int4` are game-trained weights worth benchmarking.

**Best public architecture (0.388–0.399, Pratham Jain, building on huikang / kozykappa / parthenos / ozertuu):**
- Canvas crop + up-to-3x upscale + faint magenta 0–999 coordinate grid overlay.
- **Actor:** same model, reasoning **off**, greedy, **≤56 tokens**, one line of a small command DSL (`hold ArrowRight 500; tap Space`), every ~0.25–0.4 s.
- **Coach:** same model, reasoning **on (≤2000 tokens)**, temp 0.6, **one conversation per game** (cache-friendly append-only), every ~15 s on a background thread, sees last two frames + a **change image** + the frame **before** a game-over. Emits `SCREEN / SCORE / LEARNED / PLAN / MODE / ACT / CODE`. Notes capped at 450 chars, dropped if >75 s stale.
- **Controller (`CODE:`)**: model-written `control(s)` called every 200 ms in a sandbox (≤3000 chars, no imports but `math`/`random`, no `while`, no dunder/`eval`/`open`, 20k line budget, 0.12 s timeout, 3 strikes, 75 s TTL) with pixel helpers `s.me()`, `s.find(colour, tol)`, `s.moving()`, `s.nearest()`.
- **Turns mode:** coach declares a game turn-based and plays `ACT` alone, actor replies `skip`. Accepted only if `ACT` has a mouse move and no controller runs. (Cautionary datum: coach mis-called 2048 as turn-based → **620 vs 3268 points**.)
- **Stuck escalation:** 6 unchanged replies → scripted probe list; same input 4x with no effect → prompt warning + per-screen no-op memory; empty reply → repeat last program that moved the screen.
- Practice games bypass the model entirely → hand-written numpy solvers.

---

## 4. Architecture

### 4.1 Design rules
1. **The large model is never on the 200 ms path.** It writes policy; it does not execute it.
2. **Never idle.** Idle = 0 by construction. Every grid point must hold *some* plausible input.
3. **Every tier degrades to the one below it.** Controller fails → actor; actor fails → scripted prior; prior fails → probe sweep.
4. **Optimize expected private score**, i.e. mean over 16 unknown games. Prefer broad robustness over per-game peaks.
5. **Measure locally, in paired A/B, on games the agent has never seen.**

### 4.2 Three tiers

```
                     obs (every 200 ms, 20 fps)
                              |
   ┌──────────────────────────┼──────────────────────────────┐
   |                          |                              |
TIER 0  REFLEX  (0–5 ms)   TIER 1  ACTOR (~250–400 ms)   TIER 2  COACH (5–20 s, background thread)
 numpy/pixel controller      small VLM, reasoning off      big VLM, reasoning on, 1 convo/game
 written by Tier 2           ≤56-token command DSL         sees: brief, 2 frames, change image,
 called EVERY grid point     used for menus / slow games    pre-game-over frame, OCR score trace,
 emits sequence chunks       and when no controller fits    controller telemetry, cross-game memory
   |                          |                              |
   └──────────────┬───────────┘                              |
                  v                                          v
          sequence / skip / click                   writes & repairs Tier 0 code,
          (action chunk, ≤200 steps)                sets mode, sets action vocabulary,
                                                    records what worked → memory
```

### 4.3 What we add beyond the public field

These are the bets. Each is justified by a mechanism in §1 that the public field demonstrably does not use.

| # | Lever | Mechanism | Why it is open |
|---|---|---|---|
| **A** | **Closed-loop score feedback via OCR** | Almost every game paints its score/lives on screen. OCR it each second → a reward trace. Feed deltas to the coach: "PLAN-3 gained 40/s, PLAN-2 gained 5/s." | The ground-truth reader is *not* exposed to the agent, and the starters "do not read the game's own score, so they cannot tell a move that helped from one that did not." This converts blind prompting into **measured hill-climbing inside one 10-minute episode**. Offline asset available: `osamehzabihizadeh01/gga-rapidocr-cpu-v1`. |
| **B** | **Best-of-run restart farming** | Score aggregation is **`max` over the whole run**. On any game with a restart (all 4 practice games have one; every brief that mentions game-over implies one), **N short aggressive attempts strictly dominate one cautious attempt.** Explicitly budget: probe 60–90 s → then loop aggressive attempts, keeping only the peak. | Public agents treat a game-over as a failure to recover from, not as a **free re-roll**. This is a pure win from reading `gga/state.py`. |
| **C** | **Saturation targeting** | Score **clamps at 1.0** against a *human* reference. Clickers, idle games, and short puzzles saturate trivially (`clicks X Y 40` repeated). Each saturated game is +1/16 = **+0.0625** on the board. | A genre classifier on `info['description']` can detect "click to earn / upgrade / idle" in one token pass and immediately run a max-rate click-and-upgrade loop. Cheap, high-certainty points. |
| **D** | **Cross-game memory / controller library** | One `Agent` instance plays all 32 games. Keep a persistent library of controllers + genre priors + failure notes, keyed by brief-text features and visual signature. By game 20 the agent has 19 games of experience. | The benchmark *explicitly* intends continual learning across games; no public notebook carries state across game boundaries. Also raises ordering robustness — the evaluation order is a fixed salted hash, so later games systematically benefit. |
| **E** | **RTC-style chunk stitching + lead prediction** | Issue a `sequence` chunk; estimate target velocity from the **4 frames of `obs.frames`** (and frames the agent retains itself across steps); aim at the **predicted** position at execution time (FutureRTC); re-plan early only on large visual change (FASTER); overlap-consistent re-issue (RTC). | Starters use **1 frame** and pad replies to 1.25 s. This is where the 0.825→0.118 latency loss is recovered. **Measured correction (§5.5): `obs.history` is EMPTY for a fast agent** — 299/299 steps returned `history_frames: 0`, because history only spans grid points your reply skipped. The 8 "free" frames are a consolation prize for being slow, not a resource for being fast. A fast agent gets motion from `obs.frames` (4 frames/200 ms, genuinely distinct while the game is live) plus its own retained history. **Retaining previous observations across `step()` calls is therefore mandatory, not optional.** |
| **F** | **Brief-driven routing** | `info['description']` + `info['controls']` exist for **all 32 games**. Parse once at game start into: genre, control scheme (keys/mouse/both), restart ritual, metric semantics, turn-based vs live. Select action vocabulary + controller template + explore budget from that. | Public agents feed the brief into a prompt as prose. Treating it as **structured routing data** is both cheaper and far more reliable, and it is the only mechanism that works on hidden games. |
| **G** | **Explicit explore→exploit schedule** | 10 min = **3000 grid points**. Phase 1 (0–20 s): start ritual. Phase 2 (20–90 s): systematic mechanic probing — press each key in `controls`, log screen-change magnitude + OCR score delta per key (this is MechEval's exposure framing). Phase 3 (90 s–9 min): exploit best controller, restart-farm. Phase 4 (last 30 s): stop risky play, hold the peak. | Public agents have no phase structure; they play identically at t=5 s and t=500 s. The probe results are exactly the `me()` / control-mapping grounding a Tier-0 controller needs. |
| **H** | **Serving engineering** | Prefix-cached append-only coach conversation; large-block history trimming (never small trims — they invalidate the prefix); speculative decoding via the drafter; prebuilt cache to fit the 15-min startup; bounded concurrency so the coach never starves the actor. | This is the LB leader's published edge. It is not optional at the top. |

### 4.4 Explicitly rejected
- **Fine-tuning a reactive policy as the main bet.** SIGame: 30.9% vs 47.8% for code. With 28 unseen games and no training environments, the generalization risk is severe and the compute is better spent elsewhere. *Possible* late add-on: a tiny distilled model for a single bottleneck (e.g. canvas/HUD segmentation), never for control.
- **Building a "decision model"** (fixed action-set classifier over a 247-option grid, as in the host's Drex/Jev route). The host's own leaderboard puts **every** decision model at **0.032-0.060** against 0.21-0.33 for text/VLM agents. The route is measured and it is a dead end.
- **Long reasoning on the control path.** Measured to *hurt* on the host's baselines (§2). Reasoning belongs in the background coach only, where it costs no reaction time.
- **Anything that assumes a rendering convention.** The 4 public games use **4 unrelated engines** — webpack/Phaser (`app.js`+`vendors.js`), GameMaker (`html5game/Blarglike.js`), vanilla canvas (`src/js/script.js`), and Go/Ebitengine WASM (`main.wasm`+`wasm_exec.js`). Expect the hidden 28 to be at least as varied. Fixed HUD positions, sprite templates, and engine-specific tricks are bets on one game out of 32.
   - Corollary: **native canvas size != viewport.** `games.json` documents `off_line` as a fixed 512x512 canvas centred in a 640x640 viewport, and `cavebots` as a 960x540 screen scaled into 1600x900 to kill letterbox bars that edge-scroll the camera. Canvas detection + crop + upscale is therefore load-bearing, not cosmetic.
- **Tuning on the 4 practice games.** They are 1/4 of the public half and **0** of the private half. Use them only as smoke tests.
- **Anything that touches the game's internals.** `gga/state.py` pins every bundle by sha256 and fails closed; admin-mode readings are permanently `unavailable`. Tampering scores 0, not more.
- **Turns mode by default.** The 2048 datum (620 vs 3268) says mis-classification is expensive. Gate it hard behind both a brief signal *and* a measured "screen does not change without input" test.

---

## 5. Validation infrastructure — build this first

The Kaggle LB gives 1 noisy number per ~6 h, 5/day, and never reports the private split. **Without local scoring there is no gradient.** This is the highest-leverage item in the plan and the main reason teams plateau at 0.2.

> **Two facts from the shipped harness that make this section non-optional.**
> 1. **No score readers ship.** `gga/readers/__init__.py` is literally `READERS: dict = {}`, with the note: *"Score readers, withheld from the participant dataset. The real package enumerates every game id, including held-out ones... Scoring happens in the gateway container."* A game with no reader is simply unscored. So **local runs of the 4 sample games report no score, by construction** — there is no workaround, and surrogate games with our own readers are the only route to a local number.
> 2. **Local play is not the evaluation.** *"Local runs from the dataset use the original game builds, without the evaluation's game fixes and fixed engine seeds, so behaviour and randomness can differ."* Local measurement is therefore a **proxy**, not a simulator. Treat a local delta as evidence about direction and rough size, never as a predicted leaderboard score — which is exactly why §5.3 insists on paired A/B rather than absolute numbers.

### 5.1 Local harness
- **Verified working on this machine (2026-12-06):** Python 3.13.7, `playwright==1.60.0`, `pillow`, `numpy`, plus `fastapi`+`uvicorn` (which `gga.runner` needs). Playwright's own `chromium-1223` is already installed and is the **same build number** the competition bundles in `kit/`, so the local browser matches the evaluation browser.
- `kit/` is **718 MB of the 770 MB dataset** and its Chromium is `chrome-linux64` — **unusable on macOS**. It exists so the *notebook* can play a sample game offline. The locally useful part is `gga/` (296 KB) + `kaggle_evaluation/` (344 KB) + `assets/` (22 MB) + `games.json`.
- Entry points, from the dataset root (`gga.runner` is the one that plays a whole sweep):
  ```
  GGA_HEADLESS=1 python -m gga.runner --game off_line --agent submission/agent.py --minutes 1
  GGA_HEADLESS=1 python -m gga.runner --games all  --agent submission/agent.py
  ```
- **Start from `submission/agent.py`**, the official template. It already solves the fiddly parts: both new-game cases, reload/relaunch re-opening (capped at 2 so a bad opener cannot loop), reading viewport bounds out of the `click` tool's schema rather than hardcoding them, and the `sequence duration_ms: 0` hold idiom. Its policy is Space → Enter → centre click → hold ArrowRight.
- **`print()` from the agent goes to `agent.log` in the run directory** — that is the tracer's output channel, already wired.
- **Build the tracer before the agent.** The strongest methodological advice in the forum (hengck23, *"All harness engineering starts with a tracer"*) is to build trajectory tracing/visualization first, then a **human-play recorder** → replay it as an agent → diff agent trajectory against the human trajectory → fix the largest divergence → repeat. This is exactly the right loop here, because the score reference *is* a human baseline: the diff against a human run tells you which of the 3000 grid points actually cost you score. Treat the tracer + recorder as Phase 0 deliverables, not nice-to-haves.
- The 4 practice games ship **without score readers** → locally they report no score. So the local benchmark must be **surrogate games with our own readers**.

### 5.2 Surrogate game suite (target: 20–30 scorable games, ≥10 genres)
Existing community assets:
- `alexchilton/gga-open-jam-games-test-set` — 11 jam games **with readers** (Radius Raid, Stay Off the Line, Lazer Car, Boing Kat, Captain Katamov, Terraform, Glitched 15, …)
- `teddybrown414/gga-practice-pack` — **14 scorable browser games**
- `mizeroluckygall/game-holdouts-for-gga` — additional holdouts
- `pablodiegoo/gga-benchmark-telemetry-atlas`, `dariushafshar/gga-split-probe-results` — telemetry / split probing
Then extend: harvest open-licensed jam games (itch.io / Ludum Dare / GitHub) in the under-represented genres and write readers in the host's own `gga/state.py` `Hook`/`Reader` idiom, so local and official scoring are code-identical.

### 5.3 Protocol (non-negotiable)
- **Strict holdout discipline.** Split the suite into **DEV** (iterate freely) and **HOLDOUT** (touch at most monthly, never debug against). The whole competition is a generalization test; our local setup must be too.
- **Paired A/B with the host's own statistics.** `python -m gga.scoring --run A --against B` already computes per-game pairing, mean difference, and a 95% Student-t interval. Use it; never compare unpaired means.
- **Seeds per configuration scale with the agent's own stochasticity, not the game's.** The games are repeatable, so if the agent is deterministic, **1 run per game is the exact score** and repeats are wasted compute. Budget by measured spread: run any configuration 3x on 3 games first, and if the spread is <0.01, drop to single runs for the rest. Spend the freed compute on **more games**, which is where the real uncertainty lives (16 unknown games, 1/16 each).
- **Make determinism a tested property**, not an assumption: a CI job that runs the same config twice and asserts identical per-game scores. Any drift is a bug (an unseeded sampler, a wall-clock branch) and is worth fixing on its own.
- **Latency sweep in CI.** Re-run the `off_line`-style ablation (0 / 200 / 400 / 800 / 1250 ms injected delay) on every candidate. Any change that adds decision latency must pay for itself.
- **Ablation ledger.** Every lever in §4.3 gets a row: hypothesis, measured Δ with CI, keep/kill. No un-ablated complexity ships.

### 5.4 Baseline measurement — official template, `off_line`, 1 min (2026-12-06)

The first local run is already an argument for the plan. `python -m gga.runner --game off_line --agent submission/agent.py --minutes 1`, status `ok`, 299 steps:

| Instrument | Reading | Meaning |
|---|---|---|
| `latency_frames` | **4 for all 299 steps** | every reply hit the *next* grid point — perfect reactivity, the ceiling to preserve |
| `wall_latency_s` | median **5 ms**, max 9 ms | the agent used 5 ms of its ~130 ms budget |
| `timings_s.observation` / `.action` | median 52 ms / 147 ms | harness-side round trip ≈ one grid point |
| `render_stats.speed` | **0.998** | this Mac renders the game at real time — latency experiments here are not render-starved |
| `history_frames` | **0 for all 299 steps** | see Lever E: no history for a fast agent |
| `score` / `raw_best` / `reading` | **null** | as predicted — no readers ship |
| screen activity | changed only between **0.6 s and 4.8 s** | **the agent was frozen on a menu for 55.2 s of 60 s — 92 % of the episode** |
| final frame | title screen reading `Score: 3  Highscore: 3` | human reference for this game is **781**, so normalized ≈ **0.004** |

**What this one run demonstrates, concretely:**
- The agent started the game, died in ~4 s, returned to the menu, and **never pressed Space again** — the template runs its opener only on turns 1-3. **Lever B (restart farming) and the "never idle" rule would each, alone, have multiplied this score.** The stuck ladder in §3.6 would have caught it within 6 steps.
- **`cadence_stats.lag` / `latency_frames` is the local latency instrument**, and it needs **no score reader**. A fast agent shows `{4: N}`; every slower reply shifts mass to 8, 12, 28 frames. This means the single highest-value lever — latency — **can be engineered locally on the four sample games right now**, before any surrogate suite exists. Do this first.
- **Frame-identity rate is a free local "stuck/idle" instrument**, also reader-free: 278/299 steps had a byte-identical 4-frame strip, and all 21 live steps fell inside the 4 s the game was actually running. Fraction-of-episode-with-no-visual-change is a proxy objective worth optimizing on its own.
- **Direct evidence for Lever A:** `off_line` paints `Score:` *and* `Highscore:` in large plain text on its menu. OCR gives a local score signal with no reader at all — and `Highscore` mirrors the harness's own best-over-run `max` aggregation. Check each sample game for the same; where it holds, a local gradient exists today.

### 5.5 Ablation ledger

Reader-free metrics from `tools/analyze.py`; `off_line`, 1 min, one run each.
**Single unreplicated runs — directional only.**

| # | Change | screen changed | longest still | last change | Highscore | verdict |
|---|---|---|---|---|---|---|
| 0 | official template (baseline) | 7.4 % | 55.0 s | 4.8 s | **3** | — |
| 1 | + restart farming, never-idle, brief-driven keys | **61.4 %** | **4.2 s** | 56.6 s | **26** | **KEEP** |
| 2 | + lock onto the opener seen to work | 13.4 % | 51.4 s | 8.4 s | n/a | **REVERTED** |
| 3 | + lagged credit, scoring, hysteresis | 60.4 % | 6.0 s | 59.8 s | unmeasurable | **unproven** |

**Entry 1 — the one real win.** Score 3 → 26 (8.7x) from a *blind* agent: no vision, no model. Six death→restart cycles against the baseline's single 4 s run. Confirms Lever B and the never-idle rule are both underpriced, exactly as §2 predicted. Reactivity was preserved throughout (`latency_frames` 4 on 299/299 steps, agent time ~4 ms of ~130 ms).

**Entry 2 — a regression, and the most instructive result so far.** Locking onto the "working" opener collapsed liveness to 13.4 %: the agent chose **Enter**, which does nothing in `off_line`, and pressed it 85 times into a dead menu.
> **Root cause: action-effect latency breaks naive credit assignment.** An action takes effect at the *next* grid point. Space was played at t=0.2 s, the screen moved at t=0.4 s, and the credit went to the opener played at 0.4 s — Enter. **Any feedback that maps "what changed" onto "what I did" must be lagged by at least one grid point.** The public notebook lineage lists exactly this fix ("the input feedback credited to the right command"); it was rediscovered here by walking into it.

**Entry 3 — fix works, benefit unproven.** Lagged credit correctly scored `{Space: 6, Enter: 2}` and produced 8 restarts, but liveness (60.4 %) is **within noise of plain cycling (61.4 %)**. The predicted ~18 s saving did **not** show up. Opener learning is therefore *not* justified yet on this evidence; plain cycling is simpler and as good. Revisit on games where the opener set is larger.

**The binding constraint is now measurement, not policy.** Entry 3's score could not be read at all: the episode ended mid-run, and `Highscore` only renders on the menu. A final-frame heuristic is not an instrument. **This is the empirical argument for Lever A** — extract the on-screen score every step and log it to `Action.meta` (which lands in `steps.jsonl`), so every run yields a max-over-run number regardless of where it stops. Build this before any further policy work; without it the ledger cannot grow.

### 5.6 Submission-side safety
- **Dry-run the 8 h budget**: 32 x 840 s slices must fit. Instrument per-game wall time; a wedged game steals from the tail.
- **Startup must fit 15 min** including model load — prebuild the SGLang cache, pin wheels, no network.
- **Never exceed 90 s in `step()`**: hard watchdog in the actor path; the coach is background-only and must never block.
- **Catch everything.** `step()` must be total: any exception costs one turn, but an unserializable `Action` (non-string dict keys, non-JSON values) **ends the game**. Validate every action with `gga.protocol.validate` before returning.
- **Serve unconditionally in the last cell.** `GGAInferenceServer().run()` must run on every commit, or the Submit button stays inactive — Kaggle gates submission on the saved version having written `submission.parquet`. If you guard it with `KAGGLE_IS_COMPETITION_RERUN`, the other branch **must** call `server.run_local_gateway()`. The placeholder parquet your own run writes is never scored.
- **No private feedback exists until the competition ends.** Only public scores are visible, and public shares none of the 16 private games. There is no mid-competition signal on the thing being ranked — which is the entire argument for §5.

---

## 6. Roadmap (12 weeks → 2027-03-01)

### Phase 0 — Foundation (Week 1–2) · *ship a scored submission and a local gradient*
1. Accept rules (done — `userHasEntered: true`), download full competition data, pin `harness_commit 5069720`.
2. Read remaining harness source: `gga/game.py`, `gga/inputs.py`, `gga/browser.py`, `gga/lockstep.py`, `gga/runner.py`, `gga/readers/`.
3. Stand up the **local harness** + Chromium + the 3 community game suites. Get `gga.scoring --run/--against` working end to end.
4. Reproduce a public baseline unchanged; confirm local and Kaggle agree within noise.
5. Submit **once** to validate the pipeline (startup, budget, submission file). Target ≈0.3–0.4 public.
- **Exit:** a local, seeded, paired A/B loop on ≥10 scorable games + one scored Kaggle submission.

### Phase 1 — Latency and the control path (Week 3–5) · *the biggest single win*
6. Stack: SGLang + Qwen3.8-Flash-Next W4A16 + drafter; prebuilt cache; measure tokens/s and end-to-end actor latency. Benchmark `gamescaling-9b-s3` and a smaller actor model as alternatives.
7. Implement **Tier 0** controller runtime: sandbox, pixel helpers (`me`, `find`, `moving`, `nearest`), 200 ms call budget, telemetry back to the coach.
8. Implement **Lever E**: `obs.history` motion estimation, lead-prediction aiming, RTC-style chunk stitching, change-triggered interruption.
9. Implement **Lever G**: the four-phase schedule + mechanic probing that grounds `me()` and the key→effect map.
- **Exit:** latency sweep shows ≥2x less degradation than baseline at 400 ms; general-agent local mean up measurably.

### Phase 2 — Feedback, memory, saturation (Week 6–8) · *the differentiators*
10. **Lever A**: offline OCR score reader + reward trace + coach feedback loop.
11. **Lever B**: restart detection and best-of-run attempt farming.
12. **Lever C**: saturable-genre detector + max-rate click/upgrade loop.
13. **Lever F**: brief parser → structured routing (genre, controls, restart ritual, live/turns).
14. **Lever D**: cross-game controller library + genre priors + failure notes, persisted across the 32-game sequence.
- **Exit:** each lever has an ablation row with a CI. Ship only what pays. Target local general mean ≥ 2x the Phase 0 baseline.

### Phase 3 — Breadth and robustness (Week 9–11) · *protect the private board*
15. Expand the surrogate suite to **≥10 genres**; hunt genre-specific failure modes (rhythm, card, tower defence, sports, platformer, racing, roguelike, puzzle, shooter, idle).
16. Harden every failure path: stuck escalation, menu/dialog handling, game-over recovery, pointer-lost-after-reload, `last_action.dropped` handling, browser relaunch.
17. **Lever H**: serving engineering pass — prefix caching, block trimming, speculative decoding, admission control.
18. HOLDOUT evaluation. If HOLDOUT ≪ DEV, we have overfit; cut complexity.
19. Run the 8 h end-to-end budget rehearsal.

### Phase 4 — Submission (Week 12) · *bank it*
20. Add the 4 practice-game solvers (free public points, zero private risk, zero interaction with the general path). A forum thread asks whether game-specific sample solvers are within the rules and the entire top field uses them — but ask on the **forum** (hosts do not read Discord) and get it in writing before the final week depends on it.
21. Final submissions: 3–5 reads of the chosen configuration (variance is ±0.05 — pick on the *mean*, not the max).
22. **Use both submission selections as a hedge, not a duplicate.** Two slots count and the better *private* score wins, so select two configurations that fail differently — e.g. (a) max-expected-score with controllers + turns mode enabled, (b) a conservative, low-variance build with controllers but no turns mode and aggressive fallbacks. Picking two near-identical high-public-LB runs wastes the hedge.
23. Select on **HOLDOUT local score + submission reliability**, not on public LB.
24. Write up. Research competition — a clear method write-up has standalone value, and winners must open-source anyway.

---

## 7. Risk register

| Risk | Impact | Mitigation |
|---|---|---|
| **Overfitting to the public split** | Private collapse; the single most common failure here | DEV/HOLDOUT discipline; zero tuning on the 4 practice games; decide on HOLDOUT |
| **LB noise mistaken for progress** | Weeks lost chasing ±0.05 | Local paired A/B with CIs; never act on a single board read |
| **Latency creep** | Silent score loss on reactive games | Latency sweep in CI; every feature must pay for its milliseconds |
| **90 s decision overrun** | **That game ends** at its best score | Hard watchdog in actor; coach strictly background; validate actions before return |
| **8 h budget overrun** | Tail games score **0** | Per-game wall-time instrumentation; budget rehearsal; a wedged game must be abandoned, not nursed |
| **15 min startup overrun** | **"Server never started"** — total zero | Prebuilt cache, pinned wheels, timed cold-start test |
| **Unserializable `Action`** | **Ends the game** (not just the turn) | `gga.protocol.validate` + string-key check on every return path |
| **Model-written controller misbehaves** | Wasted episode | Sandbox limits, 3-strike drop, 75 s TTL, stillness detector, always-available fallback |
| **Turns-mode misclassification** | 620 vs 3268 (measured) | Gate on brief signal **and** a measured no-input-no-change test; default live |
| **A hidden genre we never tested** | One game at 0 = −0.0625 private | Maximize genre breadth in the surrogate suite; make the "no idea what this is" fallback genuinely competent |
| **Harness/registry update mid-competition** | Silent breakage | Pin `harness_commit`; re-check `dataset_provenance.json` and API_VERSION weekly |

---

## 8. Open questions → experiment queue

1. **How much is the OCR reward loop actually worth?** (Lever A is the highest-variance bet. Ablate early.)
2. **Optimal explore budget** — is 60–90 s of probing right, or does 30 s / 150 s win? Sweep per genre.
3. **Actor model size** — does a small fast actor (≤4B) beat the 125B actor once the coach writes controllers? The coach is where quality is free; the actor is where latency is expensive. (One datum: smaller Gemma 0.036 vs larger 0.091 — but that was *without* controllers.)
4. **Does cross-game memory help or hurt?** Negative transfer between unrelated genres is plausible. Measure with shuffled game orders.
5. **Restart farming** — on which genres does best-of-N actually beat one careful run? (Should be most, but `cavebots`-style "best single battle" games may differ.) The §5.4 baseline makes this the most obviously-underpriced lever: the template banked score 3 in 4 s and then idled for 55 s.
   - Sub-question with a cheap answer: **how long is a restart ritual?** Time Space→playing on each sample game. If a restart costs 2 s and a run averages 4 s, the optimal policy is nearly pure restart-spam on short-run games.
6. **Coordinate grounding** — is the magenta 0–999 grid overlay the best mechanism, or does a pointing-capable VLM / template matching beat it?
7. **Chunk length** — what `sequence` horizon trades reactivity against latency hiding best, per genre?
8. **Is turns mode worth keeping at all?** No one has an ablation; our own reads should decide.
9. **Greedy coach vs sampled coach.** The public stack samples the coach at temperature 0.6 with 2000 reasoning tokens. Greedy decoding would make the agent near-deterministic — worth 1-run-per-config measurement and a thinner left tail (§2.4) — at some unknown cost in plan diversity. This is the highest measurement-value experiment in the queue: if greedy loses little, every later experiment gets cheaper and sharper. Run it first.
10. **Does determinism cost or gain expected score?** Related but distinct: a sampled coach occasionally finds a plan a greedy one never would, on a game where the greedy plan scores 0. Measure the *distribution*, not the mean, on games with a wide spread.

---

## 9. References

**Primary (competition files, read directly)**
`games.json` · `dataset_provenance.json` · `gga/spec.py` · `gga/protocol.py` (API 1.3) · `gga/scoring.py` · `gga/state.py` · `gga/client.py` · `gga/agent_worker.py` · `gga/lockstep.py` · `kaggle_evaluation/gga_gateway.py` · `kaggle_evaluation/gga/gga_inference_server.py` · `kaggle_evaluation/README.md`

**Official**
[generalistgaming.org](https://generalistgaming.org/) (benchmark, FAQ, `data/results.json` — human 0.701, GPT-6.2 Astra 0.332, Opus 5.5 0.262) · [Kaggle competition](https://www.kaggle.com/competitions/generalist-gaming-agent)

**Papers**
AutoPILOT [2611.28202](https://arxiv.org/pdf/2611.28202) · SIGame [2611.24590](https://arxiv.org/abs/2611.24590) · ViCoR [2611.18723](https://arxiv.org/pdf/2611.18723) · RTC [2506.07339](https://arxiv.org/abs/2506.07339) · FutureRTC [2607.24008](https://arxiv.org/pdf/2607.24008) · FASTER [2603.19199](https://arxiv.org/html/2603.19199v1) · DEFLECT [2605.19294](https://arxiv.org/pdf/2605.19294) · TaskFrame [2610.40276](https://arxiv.org/pdf/2610.40276) · DSADF [2505.08189](https://arxiv.org/pdf/2505.08189) · VideoGameBench [2505.18134](https://arxiv.org/pdf/2505.18134) · GameWorld [2604.07429](https://arxiv.org/pdf/2604.07429) · OmniGameArena [2606.09826](https://arxiv.org/pdf/2606.09826) · Orak [2506.03610](https://arxiv.org/pdf/2506.03610) · ARC-AGI-3 [2603.24621](https://arxiv.org/pdf/2603.24621) · WARC/MechEval [2611.12324](https://arxiv.org/abs/2611.12324)

**Forum threads worth tracking**
*"All harness engineering starts with a tracer"* (hengck23, [#761749](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/761749)) · *"Harness distillation using teacher steering"* ([#763460](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/763460)) · *"Are game-specific controllers for the four sample games within the rules?"* ([#762534](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion/762534)) · *"0.38 is 0.25 of sample games plus 0.13 from games you can't open"* · *"How noisy is the public LB?"* · *"Rules Clarification: Autonomous Learning"* · the AutoPILOT paper thread.

**Community (credit where used)**
Starters by the host team (`martynaplomecka`) · visual guide `asteriospanoras/gga-best-public-agents-explained-in-pictures` · agent lineage `huikang` → `kozykappa` → `ozertuu` → `parthenos` → `kindasomethin` (0.388/0.399) · local research `alexchilton`, `evgendvorkin` · serving artifacts `dfranzen/pennyroyal-v253`

> Licensing note: public notebooks and datasets are the work of their authors. Anything reused goes in with attribution, under its stated licence.
