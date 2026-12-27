"""Command line for the Coup CFR solver.

    python3 -m solver verify                         # Kuhn poker sanity check
    python3 -m solver train --iterations 20000 --out solves/coup.pkl
    python3 -m solver train --iterations 20000 --out solves/coup.pkl --resume
    python3 -m solver eval    --solve solves/coup.pkl
    python3 -m solver exploit --solve solves/coup.pkl --iterations 5000
    python3 -m solver opening --solve solves/coup.pkl
    python3 -m solver query   --solve solves/coup.pkl --hand Duke,Captain \\
        --my-coins 7 --opp-coins 3
"""

import argparse
import itertools
import os
import random
import sys

from . import game as g
from . import kuhn
from .bots import HonestBot
from .cfr import (RandomPolicy, Solver, TablePolicy, best_response, match,
                  normalise)


def _cards(text):
    if not text:
        return ()
    names = {n.lower(): i for i, n in enumerate(g.CARD_NAMES)}
    try:
        return tuple(sorted(names[x.strip().lower()] for x in text.split(",")))
    except KeyError as e:
        raise SystemExit(f"unknown card {e}; use {', '.join(g.CARD_NAMES)}")


def _pct(r, games):
    return (f"win {100 * r['win'] / games:5.1f}%  loss {100 * r['loss'] / games:5.1f}%  "
            f"draw {100 * r['draw'] / games:4.1f}%  score {r['score']:+.3f} ± {r['ci']:.3f}")


def cmd_verify(args):
    s = Solver(new_state=kuhn.new_state, seed=args.seed, label=kuhn.label)
    print(f"Kuhn poker, exact game value {kuhn.GAME_VALUE:+.4f}")
    for n in (1000, 10000, args.iterations):
        s.run(n - s.t)
        pol = s.average_policy()
        f = lambda k: pol.get(k, [0.5, 0.5])
        print(f"  t={s.t:>7,}  NashConv={kuhn.nash_conv(f):.4f}  "
              f"value={kuhn.expected_value(f, f):+.4f}")
    nc = kuhn.nash_conv(f)
    print("ok" if nc < 0.03 else "FAILED: NashConv did not fall below 0.03")
    return 0 if nc < 0.03 else 1


def cmd_train(args):
    if args.resume and os.path.exists(args.out):
        s = Solver.load(args.out)
        print(f"resuming {args.out} at t={s.t:,} with {len(s.nodes):,} infosets")
    else:
        s = Solver(seed=args.seed, rm_plus=args.rm_plus, explore=args.explore,
                   linear=not args.no_linear, max_plies=args.max_plies)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def report(solver):
        if not args.eval_games:
            return ""
        pol = TablePolicy(solver.average_policy())
        r = match(pol, RandomPolicy(), args.eval_games, seed=solver.t,
                  max_plies=solver.max_plies)
        h = match(pol, HonestBot(), args.eval_games, seed=solver.t + 1,
                  max_plies=solver.max_plies)
        return f"vs random {r['score']:+.3f}  vs honest {h['score']:+.3f}"

    s.run(args.iterations, report_every=args.report_every, report=report,
          checkpoint=args.out, checkpoint_every=args.checkpoint_every,
          workers=args.workers, batch=args.batch)
    print(f"saved {args.out}: t={s.t:,}, {len(s.nodes):,} infosets, "
          f"{s.seconds / 60:.1f} min of training")
    return 0


def cmd_eval(args):
    s = Solver.load(args.solve)
    n = args.games
    print(f"{args.solve}: t={s.t:,}, {len(s.nodes):,} infosets, "
          f"{s.seconds / 60:.1f} min of training")
    avg = TablePolicy(s.average_policy())
    cur = TablePolicy(s.current_policy())
    for name, pol in (("average", avg), ("current", cur)):
        print(f"{name} strategy")
        print(f"  vs random  {_pct(match(pol, RandomPolicy(), n, 1, s.max_plies), n)}")
        print(f"  vs honest  {_pct(match(pol, HonestBot(), n, 2, s.max_plies), n)}")
    print(f"average vs current  {_pct(match(avg, cur, n, 3, s.max_plies), n)}")
    print(f"unseen infosets met: {avg.misses + cur.misses:,} (played uniformly)")
    return 0


def cmd_exploit(args):
    s = Solver.load(args.solve)
    policy = s.average_policy()
    print(f"training a best response for {args.iterations:,} iterations ...")
    r = best_response(policy, args.iterations, seed=args.seed,
                      max_plies=s.max_plies, games=args.games,
                      report_every=args.report_every, workers=args.workers)
    print(f"  responder vs solve: {_pct(r, args.games)}")
    print(f"  exploitability >= {max(r['score'] - r['ci'], 0.0):.3f} "
          f"(payoff units, 95% lower bound; 0 = unexploitable)")
    return 0


def _show(s, key, moves_hint=None):
    node = s.nodes.get(key)
    if node is None:
        print("  (never visited)")
        return
    moves, regret, strat = node
    probs = normalise(strat)
    for m, p in zip(moves, probs):
        print(f"  {g.move_label(key[0], m):<22} {100 * p:5.1f}%")
    print(f"  (strategy weight {sum(strat):,.0f})")


def cmd_opening(args):
    s = Solver.load(args.solve)
    hands = sorted(set(tuple(sorted(h)) for h in
                       itertools.combinations_with_replacement(range(5), 2)))
    for coins, opp, who in ((1, 2, "first player, 1 coin"),
                            (2, 2, "second player after Income, 2 v 2")):
        st = g.new_game(random.Random(0), first=0)
        st.coins = [coins, opp]
        moves = st.legal()
        labels = [g.ACTION_NAMES[m] for m in moves]
        print(f"\nOpening, {who}")
        print(f"  {'hand':<22}" + "".join(f"{x[:10]:>11}" for x in labels))
        for h in hands:
            st.hands = [h, st.hands[1]]
            node = s.nodes.get(st.key())
            row = normalise(node[2]) if node else [float("nan")] * len(moves)
            name = "+".join(g.CARD_NAMES[c] for c in h)
            print(f"  {name:<22}" + "".join(f"{100 * p:10.1f}%" for p in row))
    return 0


def cmd_query(args):
    s = Solver.load(args.solve)
    phase = [p.lower() for p in g.PHASE_NAMES].index(args.phase.lower())
    hand = _cards(args.hand)
    action = None if not args.action else \
        [a.lower() for a in g.ACTION_NAMES].index(args.action.lower())
    block = _cards(args.block)[0] if args.block else None
    extra = None
    if phase == g.KEEP:
        extra = _cards(args.drawn)
    elif phase == g.LOSE:
        extra = (("end", "continue", "resolve").index(args.then), args.is_actor)
    key = (phase, len(hand), args.opp_lives, args.my_coins, args.opp_coins,
           hand, _cards(args.revealed), action, block, extra)
    print(g.describe_key(key))
    _show(s, key)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m solver", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("verify", help="check the sampler on Kuhn poker")
    p.add_argument("--iterations", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("train", help="run or resume a solve")
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-plies", type=int, default=g.MAX_PLIES)
    p.add_argument("--report-every", type=int, default=20000)
    p.add_argument("--checkpoint-every", type=int, default=100000)
    p.add_argument("--eval-games", type=int, default=0,
                   help="games vs random/honest bots at each report (0 = off)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                   help="processes to train on (default: all cores)")
    p.add_argument("--batch", type=int, default=2000,
                   help="iterations per worker between merges")
    p.add_argument("--explore", type=float, default=0.5,
                   help="share of uniform play on the traverser's trajectory")
    p.add_argument("--rm-plus", action="store_true",
                   help="regret matching+ instead of plain regret matching")
    p.add_argument("--no-linear", action="store_true",
                   help="uniform instead of linear strategy averaging")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval", help="win rate against fixed opponents")
    p.add_argument("--solve", required=True)
    p.add_argument("--games", type=int, default=4000)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("exploit", help="lower bound on exploitability")
    p.add_argument("--solve", required=True)
    p.add_argument("--iterations", type=int, default=5000)
    p.add_argument("--games", type=int, default=4000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--report-every", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.set_defaults(fn=cmd_exploit)

    p = sub.add_parser("opening", help="opening policy for all 15 hands")
    p.add_argument("--solve", required=True)
    p.set_defaults(fn=cmd_opening)

    p = sub.add_parser("query", help="policy at one information set")
    p.add_argument("--solve", required=True)
    p.add_argument("--phase", default="Act", choices=g.PHASE_NAMES)
    p.add_argument("--hand", required=True, help="e.g. Duke,Captain")
    p.add_argument("--opp-lives", type=int, default=2)
    p.add_argument("--my-coins", type=int, default=2)
    p.add_argument("--opp-coins", type=int, default=2)
    p.add_argument("--revealed", default="", help="face-up cards, both players")
    p.add_argument("--action", default="", help="pending action, e.g. Tax")
    p.add_argument("--block", default="", help="pending block card, e.g. Contessa")
    p.add_argument("--drawn", default="", help="Keep phase: the two cards drawn")
    p.add_argument("--then", default="end", choices=("end", "continue", "resolve"),
                   help="Lose phase: what happens after the loss")
    p.add_argument("--is-actor", action="store_true",
                   help="Lose phase: the loser is the player whose turn it is")
    p.set_defaults(fn=cmd_query)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
