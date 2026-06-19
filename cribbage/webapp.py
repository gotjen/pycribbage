'''
Flask JSON API + static frontend for playing/watching cribbage in a browser.
Run locally with:
    flask --app cribbage.webapp run --debug
'''

from flask import Flask, jsonify, request, render_template

from cribbage.websession import (
    MatchSession, MODES, GameOverError, IllegalActionError,
)

app = Flask(__name__)

# In-memory store, fine for local single-user dev use. Not for multi-process deployment.
GAMES: dict[str, MatchSession] = {}


def get_game(game_id: str) -> MatchSession:
    game = GAMES.get(game_id)
    if game is None:
        raise KeyError(f'No such game {game_id!r}')
    return game


@app.errorhandler(KeyError)
def handle_not_found(err):
    return jsonify(error=str(err)), 404


@app.errorhandler(GameOverError)
@app.errorhandler(IllegalActionError)
@app.errorhandler(ValueError)
def handle_bad_request(err):
    return jsonify(error=str(err)), 400


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/games', methods=['POST'])
def create_game():
    body = request.get_json(force=True) or {}
    mode = body.get('mode')
    names = body.get('names') or ['Player 1', 'Player 2']
    endscore = int(body.get('endscore', 121))
    bot_strategy = body.get('bot_strategy', 'fit')

    if mode not in MODES:
        return jsonify(error=f'mode must be one of {MODES}'), 400

    game = MatchSession(mode, tuple(names), endscore=endscore, bot_strategy=bot_strategy)
    GAMES[game.id] = game
    return jsonify(game.state()), 201


@app.route('/api/games/<game_id>/state', methods=['GET'])
def game_state(game_id):
    return jsonify(get_game(game_id).state())


@app.route('/api/games/<game_id>/action', methods=['POST'])
def submit_action(game_id):
    game = get_game(game_id)
    body = request.get_json(force=True) or {}
    seat = body.get('player')
    value = body.get('value')

    if game.pending is None:
        return jsonify(error='No pending action for this game'), 400
    if game.pending.kind == 'play' and value != 'GO':
        value = int(value)

    game.submit_action(seat, value)
    return jsonify(game.state())


@app.route('/api/games/<game_id>/step', methods=['POST'])
def step_bot(game_id):
    '''Advance a bot_bot game by exactly one move, for spectator animation'''
    game = get_game(game_id)
    game.step_bot()
    return jsonify(game.state())


if __name__ == '__main__':
    app.run(debug=True)
