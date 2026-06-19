import unittest

from cribbage.webapp import app, GAMES
from cribbage.websession import MatchSession
from cribbage.game import card_value, score_value


def legal_play_index(pending):
    '''Pick any legally playable card index from a 'play' pending action, or 'GO' if none'''
    max_value = score_value['max_tally'] - sum_cards_from_serialized(pending['inplay'])
    for idx, card in enumerate(pending['hand']):
        if card_value[card['value']] <= max_value:
            return idx
    return 'GO'


def sum_cards_from_serialized(cards):
    return sum(card_value[c['value']] for c in cards)


class TestWebSession(unittest.TestCase):
    def test_bot_bot_runs_to_completion_via_step(self):
        session = MatchSession('bot_bot', ('Terry', 'Frank'), endscore=31)
        steps = 0
        while not session.done and steps < 1000:
            session.step_bot()
            steps += 1
        self.assertTrue(session.done)
        self.assertIsNotNone(session.match.winner)

    def test_human_bot_pauses_for_human_only(self):
        session = MatchSession('human_bot', ('Henry', 'Frank'), endscore=31)
        state = session.state()
        self.assertIsNotNone(state['pending'])
        self.assertTrue(state['is_human'][state['pending']['player']])

        # discard for the human, bot's discard is auto-resolved, lands on
        # the human's first play decision
        seat = state['pending']['player']
        hand_len = len(state['pending']['hand'])
        session.submit_action(seat, [0, 1])
        state = session.state()
        self.assertFalse(state['done'])
        self.assertEqual(state['pending']['kind'], 'play')
        self.assertTrue(state['is_human'][state['pending']['player']])
        self.assertEqual(len(state['pending']['hand']), hand_len - 2)


class TestWebApp(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        GAMES.clear()

    def test_full_game_lifecycle_via_api(self):
        res = self.client.post('/api/games', json={
            'mode': 'human_bot', 'names': ['Henry', 'Frank'], 'endscore': 31,
        })
        self.assertEqual(res.status_code, 201)
        state = res.get_json()
        game_id = state['game_id']

        # play out the match, always discarding/playing the first legal option
        for _ in range(2000):
            state = self.client.get(f'/api/games/{game_id}/state').get_json()
            if state['done']:
                break
            pending = state['pending']
            value = [0, 1] if pending['kind'] == 'discard' else legal_play_index(pending)
            res = self.client.post(f'/api/games/{game_id}/action', json={
                'player': pending['player'], 'value': value,
            })
            self.assertEqual(res.status_code, 200, res.get_json())
            state = res.get_json()

        self.assertTrue(state['done'])
        self.assertIsNotNone(state['winner'])

    def test_bot_bot_step_endpoint(self):
        res = self.client.post('/api/games', json={
            'mode': 'bot_bot', 'names': ['Terry', 'Frank'], 'endscore': 31,
        })
        game_id = res.get_json()['game_id']

        for _ in range(1000):
            state = self.client.post(f'/api/games/{game_id}/step').get_json()
            if state['done']:
                break
        self.assertTrue(state['done'])

    def test_unknown_game_returns_404(self):
        res = self.client.get('/api/games/does-not-exist/state')
        self.assertEqual(res.status_code, 404)


if __name__ == '__main__':
    unittest.main()
