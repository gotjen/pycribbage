const app = document.getElementById('app');

let gameId = null;
let selected = [];   // selected hand indices, for discard (need exactly 2)
let botBotTimer = null;

function suitClass(card) {
  return (card.suit === 1 || card.suit === 2) ? 'red' : 'black'; // hearts/diamonds red
}

function cardEl(card, { selectable = false, onClick = null } = {}) {
  const el = document.createElement('div');
  el.className = `card ${suitClass(card)}`;
  el.textContent = `${card.value_char}${card.suit_char}`;
  if (selectable) {
    el.classList.toggle('selected', selected.includes(card._idx));
    el.onclick = () => onClick(card._idx);
  }
  return el;
}

function renderSetup() {
  app.innerHTML = '';
  const form = document.createElement('div');
  form.innerHTML = `
    <div class="section-label">New game</div>
    <label>Mode:
      <select id="mode">
        <option value="human_bot">Human vs Bot</option>
        <option value="human_human">Human vs Human</option>
        <option value="bot_bot">Bot vs Bot</option>
      </select>
    </label><br><br>
    <label>Player 1 name: <input id="name1" value="Player 1"></label><br>
    <label>Player 2 name: <input id="name2" value="Player 2"></label><br>
    <label>Play to: <input id="endscore" type="number" value="121"></label><br><br>
    <button id="start">Start game</button>
  `;
  app.appendChild(form);
  document.getElementById('start').onclick = startGame;
}

async function startGame() {
  const mode = document.getElementById('mode').value;
  const name1 = document.getElementById('name1').value || 'Player 1';
  const name2 = document.getElementById('name2').value || 'Player 2';
  const endscore = parseInt(document.getElementById('endscore').value, 10) || 121;

  const res = await fetch('/api/games', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode, names: [name1, name2], endscore }),
  });
  const state = await res.json();
  if (!res.ok) { alert(state.error); return; }
  gameId = state.game_id;
  renderGame(state);
}

async function submitAction(seat, value) {
  const res = await fetch(`/api/games/${gameId}/action`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ player: seat, value }),
  });
  const state = await res.json();
  if (!res.ok) { alert(state.error); return; }
  selected = [];
  renderGame(state);
}

async function stepBot() {
  const res = await fetch(`/api/games/${gameId}/step`, { method: 'POST' });
  const state = await res.json();
  renderGame(state);
}

function renderGame(state) {
  if (botBotTimer) { clearInterval(botBotTimer); botBotTimer = null; }

  app.innerHTML = '';

  const score = document.createElement('div');
  score.className = 'scoreboard';
  for (const seat of ['P1', 'P2']) {
    const span = document.createElement('span');
    span.className = state.dealer === seat ? 'dealer' : '';
    span.textContent = `${state.names[seat]}: ${state.scoreboard[seat]}`;
    score.appendChild(span);
  }
  app.appendChild(score);

  if (state.done) {
    const banner = document.createElement('div');
    banner.className = 'winner-banner';
    banner.textContent = `🏆 ${state.winner} wins!`;
    app.appendChild(banner);
  } else if (state.pending) {
    renderPending(state);
  } else {
    app.appendChild(document.createTextNode('Waiting...'));
  }

  if (state.mode === 'bot_bot' && !state.done) {
    const auto = document.createElement('button');
    auto.textContent = 'Auto-play';
    auto.onclick = () => {
      botBotTimer = setInterval(stepBot, 600);
    };
    app.appendChild(auto);

    const step = document.createElement('button');
    step.textContent = 'Step';
    step.onclick = stepBot;
    app.appendChild(step);
  }

  const logLabel = document.createElement('div');
  logLabel.className = 'section-label';
  logLabel.textContent = 'Log';
  app.appendChild(logLabel);

  const log = document.createElement('div');
  log.id = 'log';
  log.textContent = state.log.join('\n');
  app.appendChild(log);
  log.scrollTop = log.scrollHeight;

  const newGameBtn = document.createElement('button');
  newGameBtn.textContent = 'New game';
  newGameBtn.onclick = renderSetup;
  app.appendChild(newGameBtn);
}

function renderPending(state) {
  const { pending } = state;
  const isHuman = state.is_human[pending.player];

  const label = document.createElement('div');
  label.className = 'section-label';
  label.textContent = isHuman
    ? `${state.names[pending.player]}, your turn to ${pending.kind}`
    : `Waiting for ${state.names[pending.player]} (bot)...`;
  app.appendChild(label);

  const hand = document.createElement('div');
  hand.className = 'hand';
  pending.hand.forEach((card, idx) => {
    card._idx = idx;
    hand.appendChild(cardEl(card, {
      selectable: isHuman,
      onClick: (i) => onCardClick(state, i),
    }));
  });
  app.appendChild(hand);

  if (pending.kind === 'play') {
    const pileLabel = document.createElement('div');
    pileLabel.className = 'section-label';
    pileLabel.textContent = `In play (tally: ${pending.tally})`;
    app.appendChild(pileLabel);

    const pile = document.createElement('div');
    pile.className = 'pile';
    pending.inplay.forEach((card) => pile.appendChild(cardEl(card)));
    app.appendChild(pile);

    if (isHuman) {
      const goBtn = document.createElement('button');
      goBtn.textContent = 'GO';
      goBtn.onclick = () => submitAction(pending.player, 'GO');
      app.appendChild(goBtn);
    }
  }

  if (pending.kind === 'discard' && isHuman) {
    const hint = document.createElement('div');
    hint.textContent = 'Select 2 cards to discard to the crib.';
    app.appendChild(hint);

    const submitBtn = document.createElement('button');
    submitBtn.textContent = 'Discard';
    submitBtn.disabled = selected.length !== 2;
    submitBtn.onclick = () => submitAction(pending.player, selected.slice());
    app.appendChild(submitBtn);
  }

  // Note: pending is only ever a bot's action in bot_bot mode - in
  // human_bot/human_human modes, bot turns are auto-resolved server-side
  // before state() ever returns them, so isHuman is always true here
  // except when spectating bot_bot (driven by the Step/Auto-play buttons).
}

function onCardClick(state, idx) {
  const { pending } = state;

  if (pending.kind === 'play') {
    submitAction(pending.player, idx);
    return;
  }

  // discard: toggle selection, cap at 2
  const at = selected.indexOf(idx);
  if (at >= 0) {
    selected.splice(at, 1);
  } else if (selected.length < 2) {
    selected.push(idx);
  }
  renderGame(state);
}

renderSetup();
