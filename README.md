# Pokémon TCG AI Battle — ISMCTS agent (team Apex Blue)

Agent and research pipeline for the **Pokémon TCG AI Battle Challenge**
(Kaggle × The Pokémon Company × Matsuo Institute × HEROZ), Simulation
Category. Final standing: **rank 1222 / 6892**, rating **766.8** (median 610.2).

The agent is an **information-set MCTS** search that plays a Crustle-based
deck, with a Bayesian determinizer, an imitation-learned policy prior trained
on top-100 ladder replays, and a hand-written positional evaluator.

This repository is also the code companion to our Strategy Category writeup
(**[`docs/strategy_writeup.md`](docs/strategy_writeup.md)**).
Most of what is worth reading here is not the architecture — it is the
**measurement discipline**, and specifically the several times that discipline
overturned a result we had already believed.

---

## Architecture

```
observation
   ├─ ptcg_features.encode_decision   98-dim dense state + 5 card bags + per-option features
   ├─ Bayesian determinizer           samples opponent hand/deck from a deck library posterior
   ├─ ISMCTS                          PUCT, priors from the imitation net, depth-10 rollouts
   │     ├─ prior      imitation MLP (0.30 ms/call) — Crustle-specialist fine-tune
   │     └─ evaluator  hand-written heuristic (5.8 µs/call)
   └─ confidence gate                 defers to the policy net when search has no real evidence
```

Shipped configuration (`agents/_v7f_a/rollout.cfg`): `budget=4.0`,
`determinizations=3`, `rollout_depth=10`, `prior=net`, `eval=heuristic`,
`race_depth=1`, `draw_term=on`.

### Repository layout

| path | contents |
|---|---|
| `lib/` | encoders (`ptcg_features*.py`) and torch-free numpy runtimes (`net_infer.py`, `attn_infer*.py`) |
| `tools/` | harvesting, encoding, training, gauntlets, replay forensics |
| `agents/_v7f_a/` | the submitted agent |
| `agents/rule_pilot`, `greedy_probe`, `random_uniform` | baselines |
| `models/` | trained weights |
| `docs/` | design documents and the Strategy Category writeup |

**Not included:** the official cabt engine (participants download it from the
competition Data page; it is not ours to redistribute), and ~2 GB of harvested
ladder replays. Nothing here runs without the engine present.

---

## Where the data came from

Nothing was hand-labelled. The training corpus is **16,854 complete ladder
episodes** harvested through Kaggle's replay API (`tools/harvest_fast.py`,
`tools/harvest_replays.py`) — a rate-limited crawl at ~500 episodes/hour, after
2,500/hour earned an HTTP 429 block; the harvester self-throttles with a token
bucket and Retry-After-aware backoff.

Decision attribution is the subtle part: the agent with `status == "ACTIVE"` at
step *k−1* owns the action recorded at step *k* (`tools/analyze_replays.py`).
From those replays `tools/encode_dataset.py` extracts **1.4M (observation,
action) pairs**, filtered to single-pick decisions with 2–32 options and
restricted to **top-100 ranked players**, so the net imitates strong play rather
than average play. Episode-level splitting uses `crc32`, not Python's `hash()`,
which is salted per process and would silently leak across an incremental
re-encode.

```
replays ──harvest_fast──► data/harvest/*.jsonl.gz   (16,854 episodes)
        ──encode_dataset──► npz shards               (1.4M decisions)
        ──train_imitation──► models/                 (policy prior)
        ──deck_gauntlet────► field win rates         (the actual verdict)
```

## Findings that changed our decisions

![Same component, opposite verdict: the draw-odds term loses 4.6pp under a wall-clock budget and gains 3.1pp at fixed simulation count](docs/assets/wallclock_confound.png)

### 1. A wall-clock gate measures speed, not quality

We added an "outs" term to the evaluator — the probability of drawing the
energy needed to attack — and gauntleted it at a fixed **2.0 s wall-clock**
budget. Result: **−4.6pp** against the field. We nearly dropped it.

The term is computed at every rollout leaf, and it rebuilt a 60-card
`Counter` on each call: `evaluate()` went **5.8 µs → 36.7 µs**, a 6.3×
slowdown. Under a wall-clock budget both configurations spend identical time
per decision (measured: 932 ms vs 995 ms, both capped) — the slower one just
runs **far fewer simulations** inside it. The gate had measured its cost.

Re-run with a **fixed simulation count** (`sims=160`, so speed is neutralised):

| opponent | control | + draw term |
|---|---|---|
| sbc_rocket | 43.3% | 51.7% |
| sbc_archaludon | 53.3% | **68.3%** |
| **field average** | **73.1%** | **76.1%** (+3.1pp) |

The matchup that had looked catastrophic was where the term helped most.
Caching the deck's energy counts then cut `evaluate()` to 14.5 µs —
behaviour-identical on 660 real states, 0 mismatches — and the term shipped.

**Lesson:** any component with a different per-call cost must be gated at
fixed simulation count. A wall-clock budget confounds quality with speed.

### 2. The fallback path never executed

The confidence gate defers to the policy net when search gathers no real
evidence. Three released configurations selected *which* net that fallback
used, and one A/B "won" a promotion on it.

Instrumented over real games: **0 fallbacks in 425 searched decisions.** At a
2.0 s budget the search always accumulates enough visits, so the gate never
fires — every `fallback=` flag is inert. The flag earned its keep at 0.5 s,
and silently stopped meaning anything when the budget rose.

This retroactively voided a gauntlet result we had recorded as a −5.6pp loss;
the agent under test was behaviourally identical to its control.

**Lesson:** verify a code path executes before attributing a result to it.

### 3. Train/serve skew in the history features

Our attention net's largest input is a 16-token window of recent actions
(ablation: **−2.87pp top-1** when removed). The encoder accumulated it by
concatenating log streams across *all* decision rows — merging **both**
players' views of the game.

Each side's own observations already contain both players' actions, so one
stream is complete. Merging roughly doubled the events with reordered
near-duplicates **that no agent can reproduce at runtime from its own
observations**. The signature: opponent-side token share **0.50** (an
artefact of symmetrising two viewpoints) versus a true **0.32**.

Fixed to per-side streams and verified by replaying real games through the
loaded agent: **0 mismatches across 965 decisions**, runtime share 0.27.

**Lesson:** offline feature construction must be reproducible from a single
agent's observation stream. Assert it against a replay.

### 4. Ablate inputs before re-architecting them

We suspected that folding the deck-belief posterior and draw odds into one
dense token — rather than giving each its own attendable token — was muting
them. Zeroing each input on the trained net (73,203 validation rows):

| input removed | policy top-1 | value-sign |
|---|---|---|
| history | **−2.87pp** | +0.20 |
| draw odds | **−1.67pp** | **−2.28pp** |
| deck belief | −0.09pp | −0.58 |

Draw odds work fine folded. Belief contributes ~nothing — but not because
it is unattendable: it has 1,026 distinct values and healthy variance. It is
**redundant**, because the trunk already reads the opponent's deck off their
board and discard tokens. Its own token would not have fixed that. The
re-architecture would have been wasted work.

### 5. Offline gains did not transfer — four times

| component | offline metric | field result |
|---|---|---|
| imitation value head | 63.8% sign | 42.0% |
| self-play value net | 73.5% sign | 44.0%, 44.7% |
| attention as prior | +2.9pp top-1 | 46.5% |
| v7 attention evaluator | 68.8% sign | 38.3% |

Four independent attempts, all better offline than the hand-written
evaluator, all worse in games. Our final agent therefore ships a **heuristic
evaluator** and uses learned nets only as a search prior.

### 6. Search time has a ceiling, and it is not the clock limit

`remainingOverageTime` is charged the full think time per decision — no free
per-step allowance (one observed ladder agent spent **526 s of its 600 s**).
But the binding constraint is the agent's own 420 s think guard, past which
search collapses. Measured over 800 agent-games, searched decisions per game
are p50 **57**, p90 **83**, p99 **142**, max **342**:

| budget | p50 | p90 | p99 |
|---|---|---|---|
| 2.0 s | 114 s | 166 s | 284 s |
| 4.0 s | 228 s | 332 s | 568 s ⚠ |
| 6.0 s | 342 s | 498 s ⚠ | 852 s ⚠ |

At 6 s roughly 10% of games blow the guard mid-game. It also *lost* on win
rate (−2.1pp): past ~4 s, extra simulations start overriding a good prior
with noisy depth-10 rollout values. **Width beat depth** — raising
determinizations helped (+1.0pp), raising time alone hurt (−6.6pp).

---

## Evaluation methodology

- **Field gauntlets, not head-to-head.** Every candidate plays the whole
  opponent field. A change can look neutral against one sibling and wreck
  generalisation; both our largest win and our worst regression were visible
  only in field tests.
- **A control per compute pool.** The *same* agent scored 80.6% on Kaggle
  and 76.1% locally. Budget is wall-clock, so a faster box buys more
  simulations. Cross-pool comparison manufactures multi-point illusions.
- **Fixed simulation count** whenever per-call costs differ (see finding 1).
- **Measured wins only.** Components ship on gauntlet results, not on
  offline metrics (see finding 5).

## Reproducing

Requires the official engine from the competition Data page, extracted to
`pokemon-tcg-ai-battle/`.

```bash
python tools/encode_dataset.py --max-rank 100 --out data/encoded
python tools/train_imitation.py --data data/encoded --frac 1.0
python tools/deck_gauntlet.py --contenders agents/_v7f_a \
    --field agents/rule_pilot --games 50 --workers 10 --resume
```

## Licence

Our code is MIT (see `LICENSE`). It is not affiliated with or endorsed by
The Pokémon Company. Pokémon and Pokémon TCG are trademarks of Nintendo /
Creatures Inc. / GAME FREAK inc. No game assets or card art are included.
