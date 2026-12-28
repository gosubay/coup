# Coup CFR solver

A heads-up Coup solver built on Monte Carlo counterfactual regret minimisation.
It needs only Python 3.8+ and the standard library.

```bash
python3 -m solver verify                                   # Kuhn poker check, ~2 s
python3 -m solver train --iterations 1000000 --out solves/coup.pkl --eval-games 1000
python3 -m solver train --iterations 1000000 --out solves/coup.pkl --resume
python3 -m solver eval    --solve solves/coup.pkl
python3 -m solver exploit --solve solves/coup.pkl --iterations 50000
python3 -m solver opening --solve solves/coup.pkl
python3 -m solver query   --solve solves/coup.pkl --hand Duke,Captain --my-coins 7 --opp-coins 3
python3 -m unittest discover tests
```

`train` uses every core by default (`--workers`). It writes a checkpoint every
100k iterations, and `--resume` picks up from the last one.

## What it models

The rules follow the Rules tab in `index.html`.

| Decision | Options |
|---|---|
| Act | Income, Foreign Aid, Tax, Steal (target has 1+ coins), Exchange, Assassinate (3+), Coup (7+); Coup only at 10+ |
| Respond to Foreign Aid | Pass, Block(Duke) |
| Respond to Tax / Exchange | Pass, Challenge |
| Respond to Steal | Pass, Challenge, Block(Captain), Block(Ambassador) |
| Respond to Assassinate | Pass, Challenge, Block(Contessa) |
| Block after a failed challenge | Pass, or the blocks above (Steal, Assassinate) |
| Respond to a block | Accept, ChallengeBlock |
| Lose an influence | which card to reveal (skipped when both cards are the same) |
| Exchange | which cards to keep from hand + 2 drawn |

The rules engine also handles these:
- The first player starts with 1 coin and the second with 2.
- Stealing from a player with 1 coin takes 1.
- Assassination coins are paid on declaration and never refunded.
- A proven card goes back into the deck and the owner draws a replacement.
- A failed challenge against an Assassin followed by a busted Contessa is a double kill.

## Agreed limitations

- **State-only information sets.** The key is what the player to move can see
  right now and nothing about how the game got there. Claim history is not
  part of it. This is the same abstraction as the previous solve.

  `(phase, me_lives, opp_lives, me_coins, opp_coins, my_hand, revealed, pending_action, pending_block, extra)`

  `revealed` pools both players' face-up cards. `extra` holds the two cards
  drawn at a Keep decision, or what follows the loss at a Lose decision.
- **A challenged player who holds the card always reveals it.** Conceding an
  influence instead is legal, but it is dominated and would make the tree bigger.
- **Games stop after 100 decisions and count as a draw.** Under random play the
  median game lasts 13 decisions and the 99th percentile 33, so this rarely
  happens.

## Algorithm

Vanilla CFR can't finish a single pass over this tree. The two usual Monte
Carlo samplers both fail at Coup's game length:
- External sampling tries every action of the player being updated at each of
  their nodes, so its cost grows exponentially with game length.
- Outcome sampling divides by the probability of the sampled path, and at this
  depth that weight reaches about 1e17.

The earlier solver branch measured both failures.

This solver uses tabular ESCHER (McAleer et al., 2022). Each iteration, for
each player in turn:
1. It plays one game. The player being updated mixes uniform play with its
   current strategy. The opponent uses its current strategy, and chance draws
   from the deck.
2. At each of that player's decisions, it plays one rollout per legal move.
   It adds `q(move) - Σ σ·q` to that move's regret.

No importance weights are used, so every update is bounded. The opponent's
decisions along the game go into the average strategy, weighted linearly
(iteration *t* counts *t* times). `solver/cfr.py` explains why this is sound
and which measured changes from the textbook version are the defaults:
exploration 0.5 and plain regret matching rather than RM+.

The Kuhn poker check (`verify`) compares against an exact answer. NashConv
falls below 0.03 and the game value lands within 0.01 of −1/18.

## Reading a solve

- `eval` plays the average strategy and the current strategy against a
  uniform-random bot and against `HonestBot`. HonestBot never bluffs and only
  challenges a claim that card counting proves false. In a symmetric zero-sum
  game an equilibrium strategy cannot lose on average to anyone, so a negative
  score against HonestBot means the solve is not converged yet.
- `exploit` trains a fresh best response against the frozen solve and reports
  its edge. That edge is a lower bound on exploitability: the responder is only
  approximate.
- The output pickle contains only plain dicts, tuples, lists and strings, so it
  loads without this code. Each node stores its move labels next to
  `regret_sum` and `strategy_sum`.

`tools/analyze_cfr.py` reads the old solve's format, not this one.

## Measured so far

The defaults on 4 cores under CPython 3.11, at about 1,150–1,240 iterations per
second. The first 1.5M iterations took 20 minutes. Resuming to 9M brought the
total to 130 minutes. Scores are mean payoff in [−1, 1]. Each checkpoint plays
2,000 games, so each score carries ±0.04.

| iterations | infosets | vs random | vs HonestBot |
|---:|---:|---:|---:|
| 108k | 233k | +0.650 | −0.401 |
| 300k | 330k | +0.645 | −0.161 |
| 600k | 394k | +0.662 | −0.021 |
| 900k | 426k | +0.661 | +0.056 |
| 1.5M | 465k | +0.685 | +0.115 |
| 3.0M | 508k | +0.634 | +0.151 |
| 4.5M | 531k | +0.638 | +0.139 |
| 6.0M | 548k | +0.667 | +0.100 |
| 7.5M | 560k | +0.663 | +0.129 |
| 9.0M | 568k | +0.663 | +0.127 |

Final `eval` and `exploit`, 4,000 games each:

| measure | 1.5M | 9M |
|---|---:|---:|
| average strategy vs random | 81.6% wins | 81.8% wins |
| average strategy vs HonestBot | 55.5% wins, +0.111 | 58.0% wins, +0.160 |
| 300k-iteration best response vs the solve | +0.110 | +0.059 |
| exploitability, 95% lower bound | ≥ 0.079 | ≥ 0.028 |
| average vs current strategy | −0.188 | −0.120 |
| unseen infosets met in eval | 165 | 10 |

Neither benchmark bot tracks convergence any more. The score against random
has been flat since the start. The score against HonestBot stopped rising at
about 2M iterations. A Nash strategy does not try to maximise its score
against a fixed bot.

The measures that are still moving are the `exploit` bound (which more than
halved from 1.5M to 9M) and the gap between the average and current
strategies (which narrowed). **The 9M solve is still not converged.** The
tree is still growing, at about 3k new infosets per 500k iterations, and
the opening chart has mixed rows that may still be settling. The cheap way
to continue is to resume in further chunks:

```
python3 -m solver train --resume --out solves/coup.pkl --iterations 10000000
```

Re-run `exploit` after each chunk. When that bound stops falling, more
training buys little.

## Files

| file | |
|---|---|
| `game.py` | rules, state, information-set key, move labels |
| `cfr.py` | sampler, parallel training, save and load, evaluation, best response |
| `bots.py` | `HonestBot` benchmark |
| `kuhn.py` | Kuhn poker with exact NashConv, the correctness test |
| `__main__.py` | command line |
