"""Kuhn poker: the correctness check for the CFR sampler.

Three cards (J, Q, K), one each, ante 1, one bet of 1. Its game value to the
first player is exactly -1/18 and NashConv can be computed exactly by brute
force, so a solver that is wrong shows it here in seconds.
"""

from itertools import permutations, product

PASS, BET = 0, 1
CARDS = (0, 1, 2)                    # J, Q, K
DEALS = tuple(permutations(CARDS, 2))
GAME_VALUE = -1.0 / 18.0
HISTORIES = ("", "p", "b", "pb")     # decision points, by history


class KuhnState:
    __slots__ = ("cards", "history")

    def __init__(self, cards, history=""):
        self.cards = cards
        self.history = history

    @property
    def to_move(self):
        return len(self.history) % 2

    @property
    def terminal(self):
        return self.history in ("pp", "bp", "bb", "pbp", "pbb")

    def utility(self, player):
        h = self.history
        if h in ("bp", "pbp"):                        # the last bet was folded to
            winner = len(h) % 2                       # whoever bet last
            u = 1.0
        else:
            winner = 0 if self.cards[0] > self.cards[1] else 1
            u = 2.0 if "b" in h else 1.0
        return u if winner == player else -u

    def legal(self):
        return (PASS, BET)

    def key(self):
        return (self.cards[self.to_move], self.history)

    def apply(self, move, rng):
        return KuhnState(self.cards, self.history + "pb"[move])


def new_state(rng):
    return KuhnState(DEALS[rng.randrange(len(DEALS))])


def label(key, move):
    return ("Pass", "Bet")[move]


def _value(policy0, policy1, cards, history=""):
    s = KuhnState(cards, history)
    if s.terminal:
        return s.utility(0)
    pol = (policy0, policy1)[s.to_move]
    p = pol(s.key())
    return sum(p[m] * _value(policy0, policy1, cards, history + "pb"[m])
               for m in (PASS, BET))


def expected_value(policy0, policy1):
    """Player 0's exact expected payoff. Policies map key -> [p_pass, p_bet]."""
    return sum(_value(policy0, policy1, d) for d in DEALS) / len(DEALS)


def _pure_policies(player):
    keys = [(c, h) for c in CARDS for h in HISTORIES if len(h) % 2 == player]
    for bits in product((0, 1), repeat=len(keys)):
        table = {k: ((1.0, 0.0) if b == 0 else (0.0, 1.0))
                 for k, b in zip(keys, bits)}
        yield table.__getitem__


def nash_conv(policy):
    """Exact sum of both players' best-response gains against `policy`."""
    br0 = max(expected_value(p, policy) for p in _pure_policies(0))
    br1 = max(-expected_value(policy, p) for p in _pure_policies(1))
    return br0 + br1
