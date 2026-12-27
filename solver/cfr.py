"""Monte Carlo CFR for heads-up Coup.

Why not plain CFR or the usual samplers
---------------------------------------
Vanilla CFR walks the whole tree every iteration; Coup's tree has chance at
every challenge and Exchange and games run to dozens of decisions, so one pass
never finishes. The two standard Monte Carlo variants both fail here too, for
reasons the earlier solve on this repo measured:

  * external sampling enumerates every action of the player being updated at
    every one of their nodes, which is exponential in game length;
  * outcome sampling divides by the probability of the sampled trajectory, and
    at Coup's depth that weight reaches ~1e17, so a single freak sample writes a
    regret nothing later can outvote.

What this does instead (tabular ESCHER, McAleer et al. 2022)
------------------------------------------------------------
Each iteration, for each player i in turn:

  1. Walk one trajectory. Player i moves uniformly at random -- a *fixed*
     sampling policy -- the opponent follows its current strategy, chance is
     sampled from the deck.
  2. At every decision of player i on that trajectory, estimate the value of
     each legal move with one rollout in which both players follow their
     current strategies, and add  q(move) - sum(sigma * q)  to that move's
     regret.
  3. At every opponent decision on the trajectory, add the opponent's current
     strategy to its strategy sum.

Because i's sampling policy never changes, the only thing missing versus true
counterfactual regret is i's own sampling reach, which is a constant factor per
information set. Regret matching is scale invariant per information set, so the
policy is unchanged -- and there is no importance weight anywhere to explode.
Every update is bounded by the payoff range, 2.

Measured departures from the textbook version, all switchable:

  * explore=0.5: the traverser's trajectory follows uniform play half the time
    and its own current strategy otherwise. That breaks the constant-factor
    argument above (the factor now drifts slowly with the strategy) but puts
    the updates on lines the strategy actually plays. At 150k iterations it
    moved the score against HonestBot from -0.43 to -0.29.
  * plain regret matching, not RM+: with noisy one-rollout estimates RM+ kept
    zeroing regrets that were only unlucky. Plain RM was better on Kuhn and on
    Coup (-0.55 -> -0.43 against HonestBot at 150k).
  * linear averaging: iteration t adds to the average strategy with weight t,
    so the near-uniform early iterations fade out.

Both seats share one table: keys are written from the mover's perspective and
the first player is drawn at random, so the game is symmetric.

The solver is game-agnostic. A state needs: terminal, utility(p), to_move,
legal(), key(), apply(move, rng). See kuhn.py for the correctness test.
"""

import math
import multiprocessing
import os
import pickle
import random
import time

from . import game as coup

FORMAT = "coup-cfr/1"

# The solver a forked worker should run. Set by the parent just before it forks,
# so the children inherit the table instead of having it pickled to them.
_ACTIVE = None


def _run_worker(w, workers, batch):
    return _ACTIVE._worker(w, workers, batch)


def regret_match(regret):
    total = 0.0
    for r in regret:
        if r > 0.0:
            total += r
    n = len(regret)
    if total <= 0.0:
        return [1.0 / n] * n
    return [r / total if r > 0.0 else 0.0 for r in regret]


def normalise(weights):
    total = sum(weights)
    n = len(weights)
    if total <= 0.0:
        return [1.0 / n] * n
    return [w / total for w in weights]


def sample(probs, rng):
    x = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if x < acc:
            return i
    return len(probs) - 1


class Solver:
    """nodes: key -> [moves, regret_sum, strategy_sum]."""

    def __init__(self, new_state=None, seed=0, rm_plus=False, linear=True,
                 max_plies=coup.MAX_PLIES, label=None, explore=0.5):
        self.max_plies = max_plies
        # Share of uniform play in the traverser's trajectory policy; the rest
        # follows its current strategy. See the module docstring.
        self.explore = explore
        self.new_state = new_state or (lambda rng: coup.new_game(rng, max_plies))
        # (key, move) -> human-readable name, stored in the saved file
        self.label = label or (lambda key, move: coup.move_label(key[0], move))
        self.seed = seed
        self.rng = random.Random(seed)
        self.rm_plus = rm_plus
        self.linear = linear
        self.nodes = {}
        self.t = 0
        self.seconds = 0.0
        # When set, `frozen` (key -> probabilities) plays every opponent node and
        # only player 0's table learns: training then converges towards a best
        # response to the frozen policy. See best_response().
        self.frozen = None
        self._touched = None          # set inside a parallel worker

    # -------------------------------------------------------------- core --
    def _node(self, key, moves):
        node = self.nodes.get(key)
        if node is None:
            n = len(moves)
            node = self.nodes[key] = [moves, [0.0] * n, [0.0] * n]
            if self._touched is not None:
                self._touched[key] = None
        else:
            if len(node[0]) != len(moves):
                raise AssertionError(f"legal moves differ within infoset {key}")
            if self._touched is not None and key not in self._touched:
                self._touched[key] = (list(node[1]), list(node[2]))
        return node

    def _rollout(self, s, i):
        """Play to the end with both sides on their current strategies."""
        rng = self.rng
        nodes = self.nodes
        frozen = self.frozen
        while not s.terminal:
            moves = s.legal()
            n = len(moves)
            if n == 1:
                s = s.apply(moves[0], rng)
                continue
            if frozen is not None and s.to_move != i:
                probs = frozen.get(s.key())
                a = sample(probs, rng) if probs is not None else rng.randrange(n)
            else:
                node = nodes.get(s.key())
                a = -1
                if node is not None:
                    # sample in proportion to positive regret, without
                    # building the normalised strategy
                    reg = node[1]
                    tot = 0.0
                    for r in reg:
                        if r > 0.0:
                            tot += r
                    if tot > 0.0:
                        x = rng.random() * tot
                        for a, r in enumerate(reg):
                            if r > 0.0:
                                x -= r
                                if x < 0.0:
                                    break
                if a < 0:
                    a = rng.randrange(n)
            s = s.apply(moves[a], rng)
        return s.utility(i)

    def _traverse(self, i):
        rng = self.rng
        weight = float(self.t) if self.linear else 1.0
        s = self.new_state(rng)
        while not s.terminal:
            moves = s.legal()
            n = len(moves)
            if n == 1:
                s = s.apply(moves[0], rng)
                continue
            if s.to_move == i:
                node = self._node(s.key(), moves)
                sigma = regret_match(node[1])
                q = [self._rollout(s.apply(m, rng), i) for m in moves]
                v = 0.0
                for p, x in zip(sigma, q):
                    v += p * x
                reg = node[1]
                for b in range(n):
                    r = reg[b] + q[b] - v
                    reg[b] = 0.0 if (self.rm_plus and r < 0.0) else r
                if self.explore >= 1.0 or rng.random() < self.explore:
                    a = rng.randrange(n)
                else:
                    a = sample(sigma, rng)
            elif self.frozen is not None:
                probs = self.frozen.get(s.key())
                a = sample(probs, rng) if probs is not None else rng.randrange(n)
            else:
                node = self._node(s.key(), moves)
                sigma = regret_match(node[1])
                strat = node[2]
                for b in range(n):
                    strat[b] += weight * sigma[b]
                a = sample(sigma, rng)
            s = s.apply(moves[a], rng)

    def iterate(self):
        self.t += 1
        self._traverse(0)
        if self.frozen is None:
            self._traverse(1)

    # ---------------------------------------------------------- parallel --
    def _worker(self, w, workers, batch):
        """Runs in a forked child: `batch` iterations on a private copy of the
        table, returning only what changed."""
        t0 = self.t
        self.rng = random.Random(self.seed * 1000003 + t0 * 131 + w)
        self._touched = {}
        for k in range(batch):
            self.t = t0 + 1 + w + k * workers
            self._traverse(0)
            if self.frozen is None:
                self._traverse(1)
        out = []
        for key, old in self._touched.items():
            moves, reg, strat = self.nodes[key]
            if old is None:
                out.append((key, moves, reg, strat))
            else:
                out.append((key, moves,
                            [a - b for a, b in zip(reg, old[0])],
                            [a - b for a, b in zip(strat, old[1])]))
        return out

    def _round(self, pool, workers, batch):
        jobs = [pool.apply_async(_run_worker, (w, workers, batch))
                for w in range(workers)]
        for job in jobs:
            for key, moves, dreg, dstrat in job.get():
                node = self._node(key, moves)
                reg, strat = node[1], node[2]
                for b, d in enumerate(dreg):
                    r = reg[b] + d
                    reg[b] = 0.0 if (self.rm_plus and r < 0.0) else r
                for b, d in enumerate(dstrat):
                    strat[b] += d
        self.t += workers * batch

    def run(self, iterations, report_every=0, report=None, checkpoint=None,
            checkpoint_every=0, workers=1, batch=1000):
        """Train for `iterations` more iterations.

        workers > 1 forks that many processes per round of workers * batch
        iterations; each works on a snapshot of the table taken at the start
        of the round and the changes are summed afterwards. Needs the "fork"
        start method (Linux, macOS); elsewhere it falls back to one process.
        """
        if workers > 1 and "fork" not in multiprocessing.get_all_start_methods():
            print("note: no fork() on this platform; training on one process")
            workers = 1
        start = time.time()
        base = self.seconds
        done = 0
        next_report = report_every
        next_checkpoint = checkpoint_every
        global _ACTIVE
        while done < iterations:
            if workers > 1:
                step = min(batch, -(-(iterations - done) // workers))
                _ACTIVE = self
                ctx = multiprocessing.get_context("fork")
                with ctx.Pool(workers) as pool:
                    self._round(pool, workers, step)
                _ACTIVE = None
                done += workers * step
            else:
                self.iterate()
                done += 1
            self.seconds = base + time.time() - start
            if report_every and done >= next_report:
                next_report += report_every
                rate = done / max(time.time() - start, 1e-9)
                line = (f"t={self.t:>10,}  infosets={len(self.nodes):>9,}  "
                        f"{rate:7.1f} it/s")
                if report:
                    line += "  " + report(self)
                print(line, flush=True)
            if checkpoint and checkpoint_every and done >= next_checkpoint:
                next_checkpoint += checkpoint_every
                self.save(checkpoint)
        if checkpoint:
            self.save(checkpoint)

    # ---------------------------------------------------------- policies --
    def average_policy(self):
        """key -> average-strategy probabilities: the object that converges."""
        return {k: normalise(n[2]) for k, n in self.nodes.items()}

    def current_policy(self):
        """key -> regret-matching probabilities. Diagnostic; it oscillates."""
        return {k: regret_match(n[1]) for k, n in self.nodes.items()}

    # --------------------------------------------------------------- i/o --
    def save(self, path):
        """Plain dicts, tuples, lists and strings only: the file unpickles
        without this code, and every node carries its own move labels."""
        nodes = {}
        for key, (moves, regret, strat) in self.nodes.items():
            nodes[key] = {"moves": moves,
                          "actions": tuple(self.label(key, m) for m in moves),
                          "regret_sum": regret, "strategy_sum": strat}
        blob = {
            "format": FORMAT,
            "iterations": self.t,
            "seconds": self.seconds,
            "config": {"max_plies": self.max_plies, "rm_plus": self.rm_plus,
                       "linear": self.linear, "explore": self.explore,
                       "seed": self.seed,
                       "sampler": "ESCHER: fixed uniform traverser, on-policy rollouts"},
            "key_fields": coup.KEY_FIELDS,
            "rng": self.rng.getstate(),
            "nodes": nodes,
        }
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(blob, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, new_state=None, label=None):
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("format") != FORMAT:
            raise SystemExit(f"{path} is not a {FORMAT} file")
        cfg = blob["config"]
        s = cls(new_state=new_state, seed=cfg["seed"], rm_plus=cfg["rm_plus"],
                linear=cfg["linear"], max_plies=cfg["max_plies"], label=label,
                explore=cfg["explore"])
        s.t = blob["iterations"]
        s.seconds = blob.get("seconds", 0.0)
        s.rng.setstate(blob["rng"])
        s.nodes = {k: [tuple(v["moves"]), list(v["regret_sum"]),
                       list(v["strategy_sum"])]
                   for k, v in blob["nodes"].items()}
        return s


# ------------------------------------------------------------ evaluation --
class TablePolicy:
    """Plays from a key -> probabilities table; uniform where it has no entry."""

    def __init__(self, table):
        self.table = table
        self.misses = 0

    def probs(self, s, moves):
        p = self.table.get(s.key())
        if p is None or len(p) != len(moves):
            self.misses += 1
            return [1.0 / len(moves)] * len(moves)
        return p

    def choose(self, s, moves, rng):
        return moves[sample(self.probs(s, moves), rng)]


class RandomPolicy:
    def choose(self, s, moves, rng):
        return moves[rng.randrange(len(moves))]


def play(policies, rng, max_plies=coup.MAX_PLIES, first=None):
    """One game; policies[p] plays seat p. Returns the final state."""
    s = coup.new_game(rng, max_plies, first)
    while not s.terminal:
        moves = s.legal()
        m = moves[0] if len(moves) == 1 else \
            policies[s.to_move].choose(s, moves, rng)
        s = s.apply(m, rng)
    return s


def match(a, b, games, seed=0, max_plies=coup.MAX_PLIES):
    """Policy a against b; a takes the first move in exactly half the games.

    Returns dict(win, loss, draw, score, ci) where score is a's mean payoff in
    [-1, 1] and ci its 95% half-width.
    """
    rng = random.Random(seed)
    w = l = d = 0
    total = total_sq = 0.0
    for g in range(games):
        seat = g & 1
        pols = [None, None]
        pols[seat], pols[1 - seat] = a, b
        u = play(pols, rng, max_plies, first=(g >> 1) & 1).utility(seat)
        total += u
        total_sq += u * u
        if u > 0:
            w += 1
        elif u < 0:
            l += 1
        else:
            d += 1
    mean = total / games
    var = max(total_sq / games - mean * mean, 0.0)
    return {"win": w, "loss": l, "draw": d, "score": mean,
            "ci": 1.96 * math.sqrt(var / games)}


def best_response(policy, iterations, seed=1, max_plies=coup.MAX_PLIES,
                  games=2000, report_every=0, workers=1):
    """Lower bound on how exploitable `policy` (key -> probs) is.

    Trains a fresh responder against the frozen policy with the same sampler,
    then plays the responder's final regret-matching strategy against it. The
    responder is approximate, so the true exploitability is at least this.
    """
    br = Solver(seed=seed, max_plies=max_plies)
    br.frozen = policy
    br.run(iterations, report_every=report_every, workers=workers, batch=2000)
    return match(TablePolicy(br.current_policy()), TablePolicy(policy), games,
                 seed=seed, max_plies=max_plies)
