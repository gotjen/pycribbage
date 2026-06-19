'''
Synchronous driver for CribbageMatch's generator-based playmatch/playround.

CribbageMatch.playmatch() yields a PendingAction every time a player must
choose a discard or play. This module resolves each one immediately by
calling the corresponding agent's discard()/play() method - the behavior
the CLI (Examples/play_cribbage.py) relies on.
'''

from cribbage.game import CribbageMatch, PendingAction


def resolve_action(match: CribbageMatch, action: PendingAction):
    '''Ask the controlling agent to decide the pending action'''
    agent = match.agents[action.player]
    if action.kind == 'discard':
        return agent.discard(action.info['hand'], is_dealer=action.info['is_dealer'])
    elif action.kind == 'play':
        return agent.play(action.info['hand'], action.info['inplay'])
    raise ValueError(f'Unknown PendingAction kind: {action.kind}')


def run_match(match: CribbageMatch):
    '''Run a CribbageMatch to completion, letting each agent decide every pending action'''
    gen = match.playmatch()
    try:
        action = next(gen)
        while True:
            response = resolve_action(match, action)
            action = gen.send(response)
    except StopIteration:
        pass
