# Search, Not Prediction: An ISMCTS Pilot and a Deck Built to Be Piloted

**Subtitle:** How measurement discipline — not model size — produced our agent,
and the four times it overturned a result we had already believed.

*Team Apex Blue · Simulation Category rank 1222 / 6892 (rating 766.8) ·
Code: https://github.com/ApexBlue11/pokemon-tcg-ismcts-agent*

---

## 1. The thesis

Pokémon TCG is a hidden-information game with a large, highly structured action
space. Two approaches were available: learn a policy that predicts good moves,
or search over consequences. We committed to **search as the actor, learning as
the advisor** — and the single most useful thing we produced is not the agent
but the evidence for why that division held up under testing.

Our final agent is an information-set MCTS with a Bayesian determinizer, an
imitation-learned policy prior, and a **hand-written** positional evaluator.
That last choice is the one most likely to surprise: we trained four separate
learned evaluators, every one of them better than the heuristic on offline
metrics, and every one of them lost in actual games.

## 2. Where the data came from

Nothing was hand-labelled. We harvested **16,854 complete ladder episodes**
through Kaggle's replay API — a rate-limited crawl (~500 episodes/hour after we
triggered an HTTP 429 block at 2,500/hour) with a token bucket and
Retry-After-aware backoff.

Each replay is a step-indexed game log. Attributing decisions required care:
the agent with `status == "ACTIVE"` at step *k−1* owns the action recorded at
step *k*. From those we extracted **1.4 million (observation, action) pairs**,
filtered to single-pick decisions with 2–32 options, and restricted the
training set to **top-100 ranked players** so we imitated strong play rather
than average play.

The encoder (`lib/ptcg_features.py`, pure NumPy) emits a 98-dimensional dense
state, five card-identity bags (hand, both discards, both boards), and 31
features per legal option including explicit damage, HP and energy scalars.
Encoding those scalars — rather than relying on card identity — is why the net
transferred to a deck absent from its training data: it learned deck-agnostic
principles, not card memorisation.

Episode-level train/validation splitting used `crc32`, **not** Python's
`hash()`, which is salted per process and would silently re-split and leak on
any later incremental encode.

## 3. The agent

```
observation → encoder → Bayesian determinizer → ISMCTS → move
                              │                    ├─ prior: imitation net
                              │                    └─ eval: heuristic
                              └─ deck-library posterior over opponent's hidden cards
```

**Determinizer.** ISMCTS needs concrete hidden state. Rather than sampling
uniformly, we built a library of 781 decklists mined from ladder replays and
sample the opponent's hidden cards from a **hypergeometric posterior** over
that library, conditioned on every card they have revealed. The agent plays
against plausible decks, not random ones.

**Prior.** A 252k-parameter imitation network (55.0% top-1 against a 20.7%
uniform baseline) supplies PUCT priors. A Crustle-specialist fine-tune added
+1.3pp on the matching validation set.

**Evaluator.** Hand-written, 5.8 µs per call: board strength, prize race,
energy economy, a lock penalty for actives that can neither attack nor retreat,
and a draw-odds term (§5.1).

## 4. The deck, and why it fits the pilot

**Core:** 4 Mega Kangaskhan ex · 3 Dwebble → 3 Crustle
**Disruption:** 4 Crushing Hammer · 4 Xerosic's Machinations · 2 Boss's Orders
**Consistency:** 4 Buddy-Buddy Poffin · 4 Pokégear 3.0 · 4 Hilda · 4 Lillie's Determination
**Sustain:** 4 Jumbo Ice Cream · 1 Hero's Cape · 2 Battle Cage
**Energy:** 4 Mist · 4 Spiky · 4 Grow Grass · 1 Basic Grass

Mega Kangaskhan ex is the whole thesis in one card: a **Basic** with **300 HP**
whose attack, Rapid-Fire Combo, costs **three Colorless** for **200 damage**.

Three properties matter, and all three are about *pilotability*:

1. **It is a Basic.** No evolution line means no setup sequencing to get wrong.
   Our scouting found every top-15 meta deck was an evolution-plus-ability
   engine — decks whose ceiling is high and whose floor, under an imperfect
   pilot, is very low.
2. **Its cost is fully Colorless.** Any energy pays for it, so our special
   energy suite is never dead, and opposing energy denial is far less
   punishing.
3. **300 HP survives one hit from almost everything**, which converts the game
   into a race we can evaluate — exactly the regime a depth-limited search
   reads accurately.

Crustle (120 damage for G+2C) is the secondary attacker, and the disruption
package attacks the axis the wall creates: while a 300 HP body absorbs a turn,
Crushing Hammer and Xerosic's Machinations strip the energy the opponent needs
to answer it, and Jumbo Ice Cream resets the damage already invested.

We hold direct evidence for the pilotability argument. Piloting the **#1 meta
deck** with a rule-based agent, it lost **28.5–71.5** to our simple deck. Deck
strength is conditional on the pilot; we chose the deck our pilot could
actually fly.

## 5. Findings that changed the agent

### 5.1 A wall-clock gate measures speed, not quality

We added a draw-odds term to the evaluator and gauntleted it at a 2.0 s
wall-clock budget: **−4.6pp**. We nearly deleted it.

The term runs at every rollout leaf and rebuilt a 60-card `Counter` per call —
`evaluate()` went **5.8 µs → 36.7 µs**. Under a wall-clock budget both agents
spend identical time per decision (measured: 932 ms vs 995 ms, both capped);
the slower one simply runs **far fewer simulations**. The gate had measured
its cost, not its quality. Re-run at a **fixed simulation count**:

| opponent | control | + draw term |
|---|---|---|
| sbc_rocket | 43.3% | 51.7% |
| sbc_archaludon | 53.3% | **68.3%** |
| **field average** | **73.1%** | **76.1%** (+3.1pp) |

The matchup that had looked catastrophic was where it helped most. Caching the
deck's energy counts cut the evaluator to 14.5 µs — behaviour-identical on 660
real states — and the term shipped.

**Any component with a different per-call cost must be gated at fixed
simulation count.** We have since found this confound reverses conclusions.

### 5.2 The fallback path never executed

A confidence gate defers to the policy net when search finds no real evidence.
Three configurations selected *which* net it used; one won a promotion on it.

Instrumented in real games: **0 fallbacks in 425 searched decisions.** At a
2.0 s budget the search always accumulates enough visits, so the gate never
fires. Every `fallback=` flag was inert — it had earned its keep at 0.5 s and
silently stopped meaning anything when the budget rose. This voided a result
we had recorded as a −5.6pp loss; the two agents were behaviourally identical.

**Verify a code path executes before attributing a result to it.**

### 5.3 Train/serve skew in the history features

Our attention model's largest input is a 16-token window of recent actions
(**−2.87pp top-1** when ablated). The encoder built it by concatenating log
streams across all decision rows — merging **both** players' views.

Each side's own observations already contain both players' actions, so one
stream is complete. Merging doubled the events with reordered near-duplicates
**no agent can reproduce at runtime**. The signature was the opponent-side
token share: **0.50** (an artefact of symmetrising two viewpoints) versus a
true **0.32**. Fixed, then verified by replaying real games through the loaded
agent: **0 mismatches across 965 decisions**.

### 5.4 Ablate inputs before re-architecting them

We suspected that folding the deck-belief posterior into a dense token was
muting it. Zeroing each input on the trained net (73,203 validation rows):

| input removed | top-1 | value-sign |
|---|---|---|
| action history | **−2.87pp** | +0.20 |
| draw odds | **−1.67pp** | **−2.28pp** |
| deck belief | −0.09pp | −0.58 |

Belief contributes nothing — but not because it is unattendable. It has 1,026
distinct values and healthy variance; it is **redundant**, because the trunk
already reads the opponent's deck off their board and discard tokens. Its own
token would not have fixed that. We cancelled the re-architecture.

### 5.5 Offline gains did not transfer — four times

| component | offline | field |
|---|---|---|
| imitation value head | 63.8% sign | 42.0% |
| self-play value net | 73.5% sign | 44.0%, 44.7% |
| attention as prior | +2.9pp top-1 | 46.5% |
| attention evaluator | 68.8% sign | 38.3% |

Four independent attempts, all better offline, all worse in games. This is why
a hand-written evaluator ships in a 2026 agent. We treat any offline win as
unproven until a field gauntlet confirms it.

### 5.6 Width beats depth, and time has a ceiling

`remainingOverageTime` is charged the full think time per decision — one
observed ladder agent spent **526 s of its 600 s**. Measured across 800
agent-games, searched decisions per game are p50 **57**, p90 **83**, p99
**142**. Against the agent's own 420 s think guard, a 6 s budget blows the
guard in ~10% of games, collapsing search mid-game.

It also *lost* on win rate (−2.1pp): past ~4 s, extra simulations override a
good prior with noisy rollout values. Raising **determinizations** helped
(+1.0pp); raising time alone hurt (−6.6pp). More *samples of the hidden state*
beat more *search of one guess*.

![Searched decisions per game at p50/p90/p99 across three budgets, against the 420-second think-clock guard — budget 6.0 exceeds it at p90](assets/budget_ceiling.png)

## 6. Consistency, not matchup luck

Every candidate was measured against the **whole opponent field** — five
search-boosted clones of meta archetypes plus a stall deck — never head-to-head
alone. Both our largest gain and our worst regression were invisible in
head-to-head and appeared only across the field. We tracked **worst matchup**
alongside field average, because the worst matchup is what sinks a ladder run.

One methodological warning we paid for: the *same* agent scored **80.6%** on
Kaggle hardware and **76.1%** locally. Budget is wall-clock, so a faster
machine buys more simulations. We now run a **separate control in every compute
pool**; comparing across pools manufactures multi-point illusions.

## 7. What we would do next

The attention model is genuinely better than its predecessor (+0.81pp top-1,
+2.10pp value-sign on identical rows) and still has nowhere to run: its
fallback slot is dead (§5.2), the evaluator slot is too slow to gate at 85
minutes per matchup, and the prior slot adds nothing. The honest conclusion is
that we built a better model than we had a use for — and that recognising this,
rather than shipping it anyway, is the result.
