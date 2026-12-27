"""Heads-up Coup with every legal decision as a node, for the CFR solver.

Rules follow the Rules tab in index.html:

  * the first player starts with 1 coin, the second with 2
  * Steal needs a target with at least 1 coin and takes min(2, their coins)
  * Assassinate costs 3, paid on declaration and never refunded
  * 10+ coins at the start of a turn forces a Coup
  * a challenged claimant who holds the card reveals it, shuffles it back and
    draws a replacement; the challenger loses an influence
  * after losing a challenge against Assassinate or Steal the target may still
    block -- so a failed challenge followed by a busted Contessa is a double kill
  * whoever loses an influence chooses which card to reveal
  * Exchange draws two and the actor chooses which cards to keep

Two simplifications, both agreed up front:

  * a challenged player who holds the card always reveals it (conceding an
    influence instead is legal but dominated, and would inflate the tree)
  * a game is cut after `max_plies` decisions and scored as a draw

An information set is what the player to move can see right now -- lives,
coins, own hand, the pooled face-up cards and the pending claim -- and nothing
about how the game got there. That is the same abstraction as the previous
solve, extended with the three decision kinds it automated.
"""

from functools import lru_cache
from itertools import combinations

DUKE, ASSASSIN, CAPTAIN, AMBASSADOR, CONTESSA = range(5)
CARD_NAMES = ("Duke", "Assassin", "Captain", "Ambassador", "Contessa")
N_CARDS = 5
COPIES = 3

INCOME, FOREIGN_AID, TAX, STEAL, EXCHANGE, ASSASSINATE, COUP = range(7)
ACTION_NAMES = ("Income", "ForeignAid", "Tax", "Steal", "Exchange",
                "Assassinate", "Coup")
CLAIM = {TAX: DUKE, STEAL: CAPTAIN, EXCHANGE: AMBASSADOR, ASSASSINATE: ASSASSIN}
ASSASSINATE_COST = 3
COUP_COST = 7
FORCED_COUP = 10

# Decision phases.
ACT, RESPOND, BLOCK_AFTER_CHALLENGE, RESPOND_TO_BLOCK, LOSE, KEEP = range(6)
PHASE_NAMES = ("Act", "Respond", "BlockAfterChallenge", "RespondToBlock",
               "Lose", "Keep")

# Response moves. A block is encoded as the card it claims (0-4).
PASS, CHALLENGE = 5, 6

# What happens once a pending influence loss has been paid.
THEN_END, THEN_CONTINUE, THEN_RESOLVE = range(3)

DRAW = -1
MAX_PLIES = 100

_RESPONSES = {
    FOREIGN_AID: (PASS, DUKE),
    TAX: (PASS, CHALLENGE),
    EXCHANGE: (PASS, CHALLENGE),
    STEAL: (PASS, CHALLENGE, CAPTAIN, AMBASSADOR),
    ASSASSINATE: (PASS, CHALLENGE, CONTESSA),
}
# The block window that is still open after a challenge on the action failed.
_BLOCK_AFTER = {
    STEAL: (PASS, CAPTAIN, AMBASSADOR),
    ASSASSINATE: (PASS, CONTESSA),
}
_BLOCK_REPLY = (PASS, CHALLENGE)

KEY_FIELDS = ("phase", "me_lives", "opp_lives", "me_coins", "opp_coins",
              "my_hand", "revealed", "pending_action", "pending_block", "extra")


@lru_cache(maxsize=None)
def _action_list(coins, opp_has_coins):
    if coins >= FORCED_COUP:
        return (COUP,)
    acts = [INCOME, FOREIGN_AID, TAX]
    if opp_has_coins:
        acts.append(STEAL)
    acts.append(EXCHANGE)
    if coins >= ASSASSINATE_COST:
        acts.append(ASSASSINATE)
    if coins >= COUP_COST:
        acts.append(COUP)
    return tuple(acts)


@lru_cache(maxsize=None)
def keep_options(hand, drawn):
    """Distinct hands of len(hand) cards that can be kept from hand + drawn."""
    return tuple(sorted(set(combinations(sorted(hand + drawn), len(hand)))))


def _remove(hand, card):
    i = hand.index(card)
    return hand[:i] + hand[i + 1:]


def _insert(hand, card):
    return tuple(sorted(hand + (card,)))


class State:
    """One node of the game. apply() returns a new state; never mutate in place."""

    __slots__ = ("hands", "coins", "dead", "deck", "actor", "to_move", "phase",
                 "action", "block", "then", "drawn", "ply", "winner",
                 "max_plies")

    def clone(self):
        s = State.__new__(State)
        s.hands = list(self.hands)
        s.coins = list(self.coins)
        s.dead = self.dead
        s.deck = list(self.deck)
        s.actor = self.actor
        s.to_move = self.to_move
        s.phase = self.phase
        s.action = self.action
        s.block = self.block
        s.then = self.then
        s.drawn = self.drawn
        s.ply = self.ply
        s.winner = self.winner
        s.max_plies = self.max_plies
        return s

    # ------------------------------------------------------------ queries --
    @property
    def terminal(self):
        return self.winner is not None

    def utility(self, player):
        """+1 win, -1 loss, 0 draw (ply cap)."""
        if self.winner == DRAW:
            return 0.0
        return 1.0 if self.winner == player else -1.0

    def legal(self):
        ph = self.phase
        if ph == ACT:
            me = self.actor
            return _action_list(self.coins[me], self.coins[1 - me] > 0)
        if ph == RESPOND:
            return _RESPONSES[self.action]
        if ph == BLOCK_AFTER_CHALLENGE:
            return _BLOCK_AFTER[self.action]
        if ph == RESPOND_TO_BLOCK:
            return _BLOCK_REPLY
        if ph == LOSE:
            return tuple(sorted(set(self.hands[self.to_move])))
        return keep_options(self.hands[self.actor], self.drawn)

    def key(self):
        """Information set of the player to move. See KEY_FIELDS."""
        p = self.to_move
        o = 1 - p
        ph = self.phase
        if ph == KEEP:
            extra = self.drawn
        elif ph == LOSE:
            extra = (self.then, p == self.actor)
        else:
            extra = None
        return (ph, len(self.hands[p]), len(self.hands[o]),
                self.coins[p], self.coins[o], self.hands[p], self.dead,
                self.action, self.block, extra)

    def census(self):
        """Copies of each card across hands, face-up cards, deck and an open
        Exchange draw. Always COPIES of each."""
        n = list(self.deck)
        for c in self.hands[0] + self.hands[1] + self.dead + (self.drawn or ()):
            n[c] += 1
        return n

    # --------------------------------------------------------- transition --
    def apply(self, move, rng):
        """The state after the player to move plays `move`. Chance events
        (replacement draws, Exchange draws) are sampled from `rng`."""
        s = self.clone()
        s.ply += 1
        ph = s.phase
        if ph == ACT:
            s._act(move, rng)
        elif ph == RESPOND:
            s._respond(move, rng)
        elif ph == BLOCK_AFTER_CHALLENGE:
            if move == PASS:
                s._resolve(rng)
            else:
                s._claim_block(move)
        elif ph == RESPOND_TO_BLOCK:
            s._reply_to_block(move, rng)
        elif ph == LOSE:
            p = s.to_move
            s.hands[p] = _remove(s.hands[p], move)
            s.dead = _insert(s.dead, move)
            then, s.then = s.then, None
            s._continue(then, rng)
        else:
            s._keep(move)
        if s.winner is None and s.ply >= s.max_plies:
            s.winner = DRAW
        return s

    def _act(self, a, rng):
        me = self.actor
        self.action = a
        if a == INCOME:
            self.coins[me] += 1
            self._end_turn()
        elif a == COUP:
            self.coins[me] -= COUP_COST
            self._lose(1 - me, THEN_END, rng)
        else:
            if a == ASSASSINATE:
                self.coins[me] -= ASSASSINATE_COST    # never refunded
            self.phase = RESPOND
            self.to_move = 1 - me

    def _respond(self, r, rng):
        actor = self.actor
        if r == PASS:
            self._resolve(rng)
        elif r == CHALLENGE:
            card = CLAIM[self.action]
            if card in self.hands[actor]:
                self._replace(actor, card, rng)
                self._lose(1 - actor, THEN_CONTINUE, rng)
            else:
                self._lose(actor, THEN_END, rng)       # action fizzles
        else:
            self._claim_block(r)

    def _claim_block(self, card):
        self.block = card
        self.phase = RESPOND_TO_BLOCK
        self.to_move = self.actor

    def _reply_to_block(self, r, rng):
        actor = self.actor
        blocker = 1 - actor
        if r == PASS:
            self._end_turn()                           # blocked
            return
        card = self.block
        if card in self.hands[blocker]:
            self._replace(blocker, card, rng)
            self._lose(actor, THEN_END, rng)           # still blocked
        else:
            self._lose(blocker, THEN_RESOLVE, rng)     # block fails, action lands

    def _lose(self, p, then, rng):
        h = self.hands[p]
        if len(h) == 1:
            self.hands[p] = ()
            self.dead = _insert(self.dead, h[0])
            self.winner = 1 - p
        elif h[0] == h[1]:
            self.hands[p] = (h[0],)
            self.dead = _insert(self.dead, h[0])
            self._continue(then, rng)
        else:
            self.phase = LOSE
            self.to_move = p
            self.then = then

    def _continue(self, then, rng):
        if then == THEN_END:
            self._end_turn()
        elif then == THEN_RESOLVE:
            self._resolve(rng)
        elif self.action in _BLOCK_AFTER:
            # the claim survived a challenge; the target may still block
            self.phase = BLOCK_AFTER_CHALLENGE
            self.to_move = 1 - self.actor
        else:
            self._resolve(rng)

    def _resolve(self, rng):
        a = self.action
        me = self.actor
        opp = 1 - me
        if a == FOREIGN_AID:
            self.coins[me] += 2
        elif a == TAX:
            self.coins[me] += 3
        elif a == STEAL:
            n = min(2, self.coins[opp])
            self.coins[opp] -= n
            self.coins[me] += n
        elif a == ASSASSINATE:
            self._lose(opp, THEN_END, rng)
            return
        elif a == EXCHANGE:
            self.drawn = tuple(sorted((self._draw(rng), self._draw(rng))))
            opts = keep_options(self.hands[me], self.drawn)
            if len(opts) == 1:
                self._keep(opts[0])
            else:
                self.phase = KEEP
                self.to_move = me
            return
        self._end_turn()

    def _keep(self, kept):
        me = self.actor
        pool = list(self.hands[me] + self.drawn)
        for c in kept:
            pool.remove(c)
        for c in pool:
            self.deck[c] += 1
        self.hands[me] = tuple(kept)
        self.drawn = None
        self._end_turn()

    def _draw(self, rng):
        deck = self.deck
        x = rng.randrange(sum(deck))
        for c in range(N_CARDS):
            x -= deck[c]
            if x < 0:
                deck[c] -= 1
                return c
        raise AssertionError("empty deck")

    def _replace(self, p, card, rng):
        """A proven card goes back into the deck and p draws a replacement."""
        self.deck[card] += 1
        self.hands[p] = _insert(_remove(self.hands[p], card), self._draw(rng))

    def _end_turn(self):
        self.actor = 1 - self.actor
        self.to_move = self.actor
        self.phase = ACT
        self.action = None
        self.block = None


def new_game(rng, max_plies=MAX_PLIES, first=None):
    """Deal a fresh game. `first` is the seat that moves first (random if None);
    it starts with 1 coin and the other seat with 2."""
    s = State.__new__(State)
    s.deck = [COPIES] * N_CARDS
    s.hands = [(), ()]
    s.dead = ()
    for p in (0, 1):
        s.hands[p] = tuple(sorted((s._draw(rng), s._draw(rng))))
    if first is None:
        first = rng.randrange(2)
    s.coins = [2, 2]
    s.coins[first] = 1
    s.actor = s.to_move = first
    s.phase = ACT
    s.action = s.block = s.then = s.drawn = s.winner = None
    s.ply = 0
    s.max_plies = max_plies
    return s


# --------------------------------------------------------------- labels --
def move_label(phase, move):
    if phase == ACT:
        return ACTION_NAMES[move]
    if phase == LOSE:
        return f"Lose({CARD_NAMES[move]})"
    if phase == KEEP:
        return "Keep(" + ",".join(CARD_NAMES[c] for c in move) + ")"
    if move == PASS:
        return "Accept" if phase == RESPOND_TO_BLOCK else "Pass"
    if move == CHALLENGE:
        return "ChallengeBlock" if phase == RESPOND_TO_BLOCK else "Challenge"
    return f"Block({CARD_NAMES[move]})"


def describe_key(key):
    """Information-set key -> dict with names instead of integer tags."""
    d = dict(zip(KEY_FIELDS, key))
    names = lambda cards: [CARD_NAMES[c] for c in cards]
    d["phase"] = PHASE_NAMES[d["phase"]]
    d["my_hand"] = names(d["my_hand"])
    d["revealed"] = names(d["revealed"])
    if d["pending_action"] is not None:
        d["pending_action"] = ACTION_NAMES[d["pending_action"]]
    if d["pending_block"] is not None:
        d["pending_block"] = CARD_NAMES[d["pending_block"]]
    if d["phase"] == "Keep":
        d["extra"] = {"drawn": names(d["extra"])}
    elif d["phase"] == "Lose":
        then, is_actor = d["extra"]
        d["extra"] = {"then": ("end", "continue", "resolve")[then],
                      "is_actor": is_actor}
    return d
