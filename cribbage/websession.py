'''
Session wrapper that drives CribbageMatch.playmatch() for use behind a web
API. Bot-controlled players are resolved immediately; human-controlled
('web' strategy) players cause the session to pause on a PendingAction
until `submit_action` supplies their choice.
'''

import uuid

from cribbage.game import CribbageMatch, PendingAction, sum_cards
from cribbage.engine import CribAgent
from cribbage.cards import Card

MODES = ('human_human', 'human_bot', 'bot_bot')

# CribbageMatch identifies seats with bool (True=agent1, False=agent2), which
# JSON would silently mangle into "true"/"false" string keys. Use clear
# string labels at the API boundary instead.
SEAT_LABEL = {True: 'P1', False: 'P2'}
LABEL_SEAT = {v: k for k, v in SEAT_LABEL.items()}


def seat_from_label(label: str) -> bool:
    if label not in LABEL_SEAT:
        raise ValueError(f'Unknown seat {label!r}, expected one of {list(LABEL_SEAT)}')
    return LABEL_SEAT[label]


def serialize_card(c: Card) -> dict:
    return {'suit': c.Suit, 'value': c.Value, 'suit_char': c.suit_char,
            'value_char': c.value_char, 'str': str(c)}


def serialize_hand(hand):
    return [serialize_card(c) for c in hand]


class GameOverError(Exception):
    pass


class IllegalActionError(Exception):
    pass


class MatchSession:
    def __init__(self, mode: str, names: tuple, endscore: int = 120, bot_strategy: str = 'fit'):
        if mode not in MODES:
            raise ValueError(f'Unknown mode {mode!r}, expected one of {MODES}')

        self.id = uuid.uuid4().hex
        self.mode = mode
        self.is_human = {
            'human_human': {True: True, False: True},
            'human_bot':   {True: True, False: False},
            'bot_bot':     {True: False, False: False},
        }[mode]
        # bot_bot has no human to pause for, so pause after every single
        # decision anyway - lets a spectator step through it via step_bot()
        self.auto_play_bots = mode != 'bot_bot'

        agent1 = CribAgent('web' if self.is_human[True] else bot_strategy, names[0])
        agent2 = CribAgent('web' if self.is_human[False] else bot_strategy, names[1])

        self.match = CribbageMatch(agent1, agent2, endscore=endscore, verbose=False)
        self._gen = self.match.playmatch()
        self.pending: PendingAction = None
        self.done = False

        try:
            self._drive(next(self._gen))
        except StopIteration:
            self.done = True

    def _resolve_bot(self, action: PendingAction):
        agent = self.match.agents[action.player]
        if action.kind == 'discard':
            return agent.discard(action.info['hand'], is_dealer=action.info['is_dealer'])
        return agent.play(action.info['hand'], action.info['inplay'])

    def _drive(self, action: PendingAction):
        '''Auto-resolve bot turns until a human must act, the match ends,
        or (in bot_bot mode) immediately - so a spectator can step through it'''
        try:
            while self.auto_play_bots and not self.is_human[action.player]:
                action = self._gen.send(self._resolve_bot(action))
            self.pending = action
        except StopIteration:
            self.pending = None
            self.done = True

    def submit_action(self, seat_label: str, value):
        '''Feed a human player's discard/play choice back into the match'''
        player = seat_from_label(seat_label)

        if self.done:
            raise GameOverError('Match is already finished')
        if self.pending is None or self.pending.player != player:
            raise IllegalActionError("Not this player's turn to act")
        if not self.is_human[player]:
            raise IllegalActionError('This player is bot-controlled')

        try:
            self._drive(self._gen.send(value))
        except StopIteration:
            self.pending = None
            self.done = True

    def step_bot(self):
        '''Resolve exactly one bot decision (bot_bot spectator mode), for stepwise animation'''
        if self.done or self.pending is None:
            return
        if self.is_human[self.pending.player]:
            raise IllegalActionError('Pending action belongs to a human player')

        response = self._resolve_bot(self.pending)
        try:
            self.pending = self._gen.send(response)
        except StopIteration:
            self.pending = None
            self.done = True

    def state(self, log_tail: int = 30) -> dict:
        names = {SEAT_LABEL[s]: self.match.agents[s].name for s in (True, False)}

        pending = None
        if self.pending is not None:
            pending = {
                'kind': self.pending.kind,
                'player': SEAT_LABEL[self.pending.player],
                'hand': serialize_hand(self.pending.info['hand']),
            }
            if self.pending.kind == 'discard':
                pending['is_dealer'] = self.pending.info['is_dealer']
            else:
                pending['inplay'] = serialize_hand(self.pending.info['inplay'])
                pending['tally'] = sum_cards(self.pending.info['inplay'])

        return {
            'game_id': self.id,
            'mode': self.mode,
            'names': names,
            'is_human': {SEAT_LABEL[s]: self.is_human[s] for s in (True, False)},
            'dealer': SEAT_LABEL[self.match.dealer],
            'scoreboard': {SEAT_LABEL[s]: self.match.scoreboard[s] for s in (True, False)},
            'pending': pending,
            'done': self.done,
            'winner': self.match.agents[self.match.winner].name if self.done and self.match.winner is not None else None,
            'log': self.match.log[-log_tail:],
        }
