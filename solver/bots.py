"""Fixed benchmark opponents for the solve.

Win rate against a fixed opponent cannot fool itself the way an exploitability
estimate can: the opponent never adapts. HonestBot never bluffs and only
challenges a claim that card counting proves false. It uses only what the
player to move can see -- its own hand, coins, lives and the face-up cards.
"""

from . import game as g

# Most to least worth keeping.
_VALUE = {g.DUKE: 5, g.ASSASSIN: 4, g.CAPTAIN: 3, g.CONTESSA: 2, g.AMBASSADOR: 1}


def _visible(s, card):
    return s.hands[s.to_move].count(card) + s.dead.count(card)


class HonestBot:
    def choose(self, s, moves, rng):
        me = s.to_move
        hand = s.hands[me]
        ph = s.phase
        if ph == g.ACT:
            for a, ok in ((g.COUP, True),
                          (g.ASSASSINATE, g.ASSASSIN in hand),
                          (g.TAX, g.DUKE in hand),
                          (g.STEAL, g.CAPTAIN in hand and s.coins[1 - me] >= 2),
                          (g.EXCHANGE, g.AMBASSADOR in hand)):
                if ok and a in moves:
                    return a
            return g.INCOME
        if ph in (g.RESPOND, g.BLOCK_AFTER_CHALLENGE):
            for m in moves:
                if m < g.PASS and m in hand:          # an honest block
                    return m
            if g.CHALLENGE in moves and _visible(s, g.CLAIM[s.action]) == 3:
                return g.CHALLENGE
            return g.PASS
        if ph == g.RESPOND_TO_BLOCK:
            return g.CHALLENGE if _visible(s, s.block) == 3 else g.PASS
        if ph == g.LOSE:
            return min(moves, key=_VALUE.get)
        # KEEP: the most valuable hand, preferring two different cards
        return max(moves, key=lambda k: (sum(_VALUE[c] for c in set(k)),
                                         sum(_VALUE[c] for c in k)))
