"""Rules and solver tests. Run with:  python3 -m unittest discover tests"""

import os
import pickle
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from solver import game as g                                     # noqa: E402
from solver import kuhn                                          # noqa: E402
from solver.bots import HonestBot                                # noqa: E402
from solver.cfr import RandomPolicy, Solver, match              # noqa: E402

D, A, C, M, T = g.DUKE, g.ASSASSIN, g.CAPTAIN, g.AMBASSADOR, g.CONTESSA


def state(hand0, hand1, coins=(2, 2), actor=0, dead=()):
    """A mid-game position with player `actor` to act."""
    s = g.new_game(random.Random(0), first=actor)
    deck = [g.COPIES] * g.N_CARDS
    for c in hand0 + hand1 + dead:
        deck[c] -= 1
    s.hands = [tuple(sorted(hand0)), tuple(sorted(hand1))]
    s.dead = tuple(sorted(dead))
    s.deck = deck
    s.coins = list(coins)
    return s


def play(s, *moves, seed=0):
    rng = random.Random(seed)
    for m in moves:
        assert m in s.legal(), (g.PHASE_NAMES[s.phase], m, s.legal())
        s = s.apply(m, rng)
    return s


class Rules(unittest.TestCase):
    def test_start(self):
        s = g.new_game(random.Random(3), first=1)
        self.assertEqual(s.coins, [2, 1])
        self.assertEqual(s.to_move, 1)
        self.assertEqual(s.legal(), (g.INCOME, g.FOREIGN_AID, g.TAX, g.STEAL,
                                     g.EXCHANGE))

    def test_coin_thresholds(self):
        self.assertEqual(state((D, A), (C, M), (10, 2)).legal(), (g.COUP,))
        legal = state((D, A), (C, M), (7, 2)).legal()
        self.assertIn(g.COUP, legal)
        self.assertIn(g.ASSASSINATE, legal)
        self.assertNotIn(g.ASSASSINATE, state((D, A), (C, M), (2, 2)).legal())

    def test_no_steal_from_empty(self):
        self.assertNotIn(g.STEAL, state((D, A), (C, M), (2, 0)).legal())

    def test_steal_one_coin(self):
        s = play(state((C, A), (D, M), (2, 1)), g.STEAL, g.PASS)
        self.assertEqual(s.coins, [3, 0])

    def test_assassin_cost_not_refunded(self):
        s = play(state((A, D), (T, M), (3, 2)), g.ASSASSINATE, g.CONTESSA, g.PASS)
        self.assertEqual(s.coins[0], 0)
        self.assertEqual(len(s.hands[1]), 2)
        self.assertEqual(s.to_move, 1)

    def test_challenge_then_block(self):
        # P1 challenges a real Assassin, loses a card, and may still block.
        s = play(state((A, D), (T, M), (3, 2)), g.ASSASSINATE, g.CHALLENGE)
        self.assertEqual(s.phase, g.LOSE)
        s = play(s, M)
        self.assertEqual(s.phase, g.BLOCK_AFTER_CHALLENGE)
        self.assertEqual(s.legal(), (g.PASS, g.CONTESSA))
        self.assertEqual(s.census(), [3] * 5)
        blocked = play(s, g.CONTESSA, g.PASS)
        self.assertEqual(blocked.hands[1], (T,))
        self.assertFalse(blocked.terminal)

    def test_double_kill(self):
        # failed challenge, then a bluffed Contessa is called: both cards gone
        s = play(state((A, D), (C, M), (3, 2)), g.ASSASSINATE, g.CHALLENGE, C,
                 g.CONTESSA, g.CHALLENGE)
        self.assertTrue(s.terminal)
        self.assertEqual(s.winner, 0)

    def test_busted_claim_fizzles(self):
        s = play(state((A, C), (T, M), (2, 2)), g.TAX, g.CHALLENGE, A)
        self.assertEqual(s.coins[0], 2)
        self.assertEqual(s.hands[0], (C,))
        self.assertEqual(s.to_move, 1)

    def test_proven_card_is_replaced(self):
        s = play(state((D, C), (T, M), (2, 2)), g.TAX, g.CHALLENGE)
        self.assertEqual(len(s.hands[0]), 2)
        self.assertIn(C, s.hands[0])
        self.assertEqual(s.phase, g.LOSE)        # challenger pays first
        self.assertEqual(s.to_move, 1)
        self.assertEqual(s.census(), [3] * 5)
        s = play(s, M)
        self.assertEqual(s.coins[0], 5)           # then the Tax lands

    def test_busted_block_lets_action_through(self):
        s = play(state((D, C), (A, M), (2, 2)), g.FOREIGN_AID, g.DUKE,
                 g.CHALLENGE, A)
        self.assertEqual(s.coins[0], 4)
        self.assertEqual(s.hands[1], (M,))

    def test_identical_cards_lose_without_a_decision(self):
        s = play(state((D, C), (T, T), (7, 2)), g.COUP)
        self.assertEqual(s.hands[1], (T,))
        self.assertEqual(s.phase, g.ACT)

    def test_exchange_keep_options(self):
        s = state((D, C), (A, M), (2, 2))
        s.deck = [0, 0, 0, 0, 0]
        s.deck[M] = 1
        s.deck[T] = 1                     # forces the draw to be M + T
        s.hands = [(D, C), (A, A)]
        s = play(s, g.EXCHANGE, g.PASS)
        self.assertEqual(s.phase, g.KEEP)
        self.assertEqual(s.drawn, (M, T))
        self.assertEqual(len(s.legal()), 6)
        s = play(s, (M, T))
        self.assertEqual(s.hands[0], (M, T))
        self.assertEqual(s.deck[D] + s.deck[C], 2)

    def test_ply_cap_is_a_draw(self):
        s = g.new_game(random.Random(0), max_plies=3, first=0)
        s = play(s, g.INCOME, g.INCOME, g.INCOME)
        self.assertTrue(s.terminal)
        self.assertEqual(s.utility(0), 0.0)

    def test_random_playouts(self):
        """Every card is accounted for at every node, every phase is reached,
        and the legal moves never differ within an information set."""
        rng = random.Random(7)
        seen, phases = {}, set()
        for _ in range(3000):
            s = g.new_game(rng)
            while not s.terminal:
                self.assertEqual(s.census(), [3] * 5)
                moves = s.legal()
                self.assertEqual(seen.setdefault(s.key(), moves), moves)
                phases.add(s.phase)
                s = s.apply(moves[rng.randrange(len(moves))], rng)
            self.assertEqual(s.census(), [3] * 5)
        self.assertEqual(phases, set(range(6)))

    def test_key_hides_opponent_hand(self):
        a = state((D, C), (A, M))
        b = state((D, C), (T, T))
        self.assertEqual(a.key(), b.key())


class Solving(unittest.TestCase):
    def test_kuhn_converges(self):
        s = Solver(new_state=kuhn.new_state, seed=0, label=kuhn.label)
        s.run(30000)
        pol = s.average_policy()
        f = lambda k: pol.get(k, [0.5, 0.5])
        self.assertLess(kuhn.nash_conv(f), 0.03)
        self.assertAlmostEqual(kuhn.expected_value(f, f), kuhn.GAME_VALUE,
                               delta=0.01)

    def test_coup_save_load_round_trip(self):
        s = Solver(seed=0)
        s.run(50)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "solve.pkl")
            s.save(path)
            with open(path, "rb") as f:
                blob = pickle.load(f)            # plain data, no classes needed
            node = next(iter(blob["nodes"].values()))
            self.assertEqual(len(node["actions"]), len(node["strategy_sum"]))
            t = Solver.load(path)
            self.assertEqual(t.t, 50)
            self.assertEqual(t.average_policy(), s.average_policy())
            s.run(5)
            t.run(5)                             # resumes the same RNG stream
            self.assertEqual(t.average_policy(), s.average_policy())

    def test_benchmarks(self):
        r = match(HonestBot(), RandomPolicy(), 400, seed=1)
        self.assertGreater(r["score"], 0.5)


if __name__ == "__main__":
    unittest.main()
