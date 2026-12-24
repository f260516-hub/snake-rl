import { Snake } from './snake.js';
import { QLearner, DQN } from './agents.js';

const $ = (id) => document.getElementById(id);
const board = $('board'), bctx = board.getContext('2d');
const chart = $('chart'), cctx = chart.getContext('2d');
const SIZE = 12, CELL = board.width / SIZE;
let env, agent, scores, best, mode = 'idle', state, humanTurn = 0, lastTick = 0;

function makeAgent() {
  return $('agent').value === 'q' ? new QLearner({ seed: Date.now() & 0xffff, decay: 0.98 }) : new DQN({ seed: Date.now() & 0xffff, hidden: [64], decay: 0.98, targetEvery: 150 });
}

function resetAll() {
  env = new Snake(SIZE, SIZE, (Math.random() * 1e9) >>> 0);
  agent = $('agent').value === 'human' ? null : makeAgent();
  scores = []; best = 0; mode = 'idle';
  state = env.reset();
  $('train').textContent = 'Train';
  draw(); drawChart(); stats();
}

function qValues(s) {
  if (!agent) return null;
  return agent instanceof DQN ? Array.from(agent.net.predict(s)) : agent.q(s);
}

function draw() {
  bctx.fillStyle = '#0c1210'; bctx.fillRect(0, 0, board.width, board.height);
  bctx.strokeStyle = '#16211d';
  for (let i = 0; i <= SIZE; i++) { bctx.beginPath(); bctx.moveTo(i * CELL, 0); bctx.lineTo(i * CELL, board.height); bctx.moveTo(0, i * CELL); bctx.lineTo(board.width, i * CELL); bctx.stroke(); }
  if (env.food) { bctx.fillStyle = '#f97316'; bctx.beginPath(); bctx.arc((env.food[0] + 0.5) * CELL, (env.food[1] + 0.5) * CELL, CELL * 0.38, 0, Math.PI * 2); bctx.fill(); }
  env.body.forEach(([x, y], i) => {
    const t = i / env.body.length;
    bctx.fillStyle = i === 0 ? '#bbf7d0' : `hsl(142, 70%, ${50 - t * 25}%)`;
    bctx.fillRect(x * CELL + 2, y * CELL + 2, CELL - 4, CELL - 4);
  });
  bctx.fillStyle = '#e6f0ec'; bctx.font = '14px system-ui'; bctx.fillText(`score ${env.score}`, 8, 18);
  const q = qValues(state);
  for (let a = 0; a < 3; a++) {
    if (!q) { $(`q${a}`).style.width = '0'; continue; }
    const lo = Math.min(...q), hi = Math.max(...q), span = hi - lo || 1;
    $(`q${a}`).style.width = `${10 + ((q[a] - lo) / span) * 90}%`;
    $(`q${a}`).style.background = q[a] === hi ? '#22c55e' : '#4b6359';
  }
}

function drawChart() {
  const W = chart.width, H = chart.height;
  cctx.fillStyle = '#0c1210'; cctx.fillRect(0, 0, W, H);
  if (!scores.length) return;
  const maxS = Math.max(5, ...scores), n = scores.length;
  const x = (i) => (n === 1 ? W / 2 : (i / (n - 1)) * (W - 20) + 10), y = (s) => H - 10 - (s / maxS) * (H - 25);
  cctx.fillStyle = 'rgba(134,160,150,.45)';
  scores.forEach((s, i) => cctx.fillRect(x(i) - 1, y(s) - 1, 2, 2));
  cctx.strokeStyle = '#f97316'; cctx.lineWidth = 2; cctx.beginPath();
  let sum = 0;
  scores.forEach((s, i) => { sum += s; if (i >= 50) sum -= scores[i - 50]; const avg = sum / Math.min(50, i + 1); i ? cctx.lineTo(x(i), y(avg)) : cctx.moveTo(x(i), y(avg)); });
  cctx.stroke();
  cctx.fillStyle = '#86a096'; cctx.font = '12px system-ui'; cctx.fillText(`best ${maxS}`, 10, 14);
}

function stats() {
  const last = scores.slice(-50);
  $('eps').textContent = scores.length;
  $('avg').textContent = last.length ? (last.reduce((a, b) => a + b, 0) / last.length).toFixed(1) : '0';
  $('best').textContent = best;
  $('eps-rate').textContent = agent ? `${Math.round(agent.epsilon * 100)}%` : '-';
  $('loss').textContent = agent instanceof DQN && agent.lastLoss ? agent.lastLoss.toFixed(3) : '-';
}

function endGame() {
  scores.push(env.score); best = Math.max(best, env.score);
  if (agent && mode === 'train') agent.endEpisode();
  state = env.reset();
}

function stepAgent(greedy) {
  const a = agent.act(state, greedy);
  const { state: s2, reward, done } = env.step(a);
  if (!greedy) agent.learn(state, a, reward, s2, done);
  state = s2;
  if (done) endGame();
  return done;
}

function loop(now) {
  if (mode === 'train') {
    if ($('render').checked) {
      if (now - lastTick > 1000 / (5 * Number($('speed').value))) { stepAgent(false); lastTick = now; draw(); }
    } else {
      // Fast training: play many moves per frame within a time budget, drawing only at the end.
      const t0 = performance.now(), budget = 4 + Number($('speed').value) * 0.5;
      while (performance.now() - t0 < budget) stepAgent(false);
      draw();
    }
    drawChart(); stats();
  } else if (mode === 'watch' || mode === 'human') {
    if (now - lastTick > (mode === 'human' ? 140 : 70)) {
      lastTick = now;
      if (mode === 'watch') stepAgent(true);
      else { const r = env.step(humanTurn); humanTurn = 0; state = r.state; if (r.done) { endGame(); mode = 'idle'; $('watch').textContent = 'Play'; } }
      draw(); drawChart(); stats();
    }
  }
  requestAnimationFrame(loop);
}

$('train').onclick = () => {
  if (!agent) return;
  mode = mode === 'train' ? 'idle' : 'train';
  $('train').textContent = mode === 'train' ? 'Pause' : 'Train';
  $('watch').textContent = 'Watch it play';
};
$('watch').onclick = () => {
  if (!agent) { mode = 'human'; state = env.reset(); board.focus(); return; }
  mode = mode === 'watch' ? 'idle' : 'watch';
  $('watch').textContent = mode === 'watch' ? 'Stop watching' : 'Watch it play';
  $('train').textContent = 'Train';
};
$('reset').onclick = resetAll;
$('agent').onchange = () => { resetAll(); $('watch').textContent = agent ? 'Watch it play' : 'Play'; $('train').disabled = !agent; };
document.addEventListener('keydown', (e) => {
  if (mode !== 'human') return;
  const want = { ArrowRight: 0, ArrowDown: 1, ArrowLeft: 2, ArrowUp: 3 }[e.key];
  if (want === undefined) return;
  e.preventDefault();
  if (want === (env.dir + 1) % 4) humanTurn = 1; else if (want === (env.dir + 3) % 4) humanTurn = 2;
});

resetAll();
requestAnimationFrame(loop);
