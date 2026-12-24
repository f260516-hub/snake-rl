import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Snake, stateKey, rng } from '../src/snake.js';
import { MLP } from '../src/nn.js';
import { QLearner, DQN, runEpisode } from '../src/agents.js';

test('snake moves, turns, grows on food and dies on walls', () => {
  const env = new Snake(10, 10, 1);
  env.food = [env.body[0][0] + 1, env.body[0][1]];
  const r = env.step(0);
  assert.equal(r.reward, 10); assert.equal(env.body.length, 4); assert.equal(env.score, 1);
  env.step(2); // turn left: now heading up
  assert.equal(env.dir, 3);
  let res;
  for (let i = 0; i < 20 && !env.done; i++) res = env.step(0);
  assert.equal(res.done, true); assert.equal(res.reward, -10);
  assert.throws(() => env.step(0));
});

test('state features report danger and food direction', () => {
  const env = new Snake(6, 6, 2);
  env.body = [[5, 2], [4, 2], [3, 2]]; env.dir = 0; env.food = [0, 0];
  const s = env.state();
  assert.deepEqual(s.slice(0, 3), [1, 0, 0]);   // wall straight ahead
  assert.deepEqual(s.slice(3, 7), [1, 0, 0, 0]); // heading right
  assert.deepEqual(s.slice(7), [1, 0, 1, 0]);    // food is left and up
  assert.equal(stateKey(s), stateKey([...s]));
});

test('moving into the cell the tail is leaving is allowed', () => {
  const env = new Snake(6, 6, 3);
  env.body = [[2, 2], [3, 2], [3, 3], [2, 3]]; env.dir = 1; env.food = [5, 5]; // head moving down into the tail cell
  const r = env.step(0);
  assert.equal(r.done, false);
});

test('neural network gradients match finite differences', () => {
  const net = new MLP([4, 5, 3], rng(7));
  const batch = [{ x: [0.5, -1, 2, 0.1], target: [1, 0, -1], mask: [1, 0, 1] }, { x: [1, 1, -0.5, 0.3], target: [0, 2, 0], mask: [0, 1, 0] }];
  const { gW } = net.gradients(batch);
  const loss = () => net.gradients(batch).loss;
  for (const [l, k] of [[0, 0], [0, 7], [1, 3], [1, 14]]) {
    const old = net.W[l][k], h = 1e-5;
    net.W[l][k] = old + h; const up = loss();
    net.W[l][k] = old - h; const down = loss();
    net.W[l][k] = old;
    assert.ok(Math.abs((up - down) / (2 * h) - gW[l][k]) < 1e-5, `layer ${l} weight ${k}`);
  }
});

test('the network can learn XOR with Adam', () => {
  const net = new MLP([2, 8, 1], rng(3));
  const data = [[[0, 0], [0]], [[0, 1], [1]], [[1, 0], [1]], [[1, 1], [0]]].map(([x, t]) => ({ x, target: t }));
  for (let i = 0; i < 3000; i++) net.train(data, 0.01);
  for (const { x, target } of data) assert.ok(Math.abs(net.predict(x)[0] - target[0]) < 0.1, `${x}`);
});

test('tabular Q-learning learns to play far better than random', () => {
  const env = new Snake(10, 10, 5);
  const agent = new QLearner({ seed: 5, decay: 0.98 });
  for (let i = 0; i < 400; i++) runEpisode(env, agent);
  let learned = 0, random = 0;
  const randomAgent = { act: () => Math.floor(Math.random() * 3) };
  for (let i = 0; i < 30; i++) {
    learned += runEpisode(env, agent, { greedy: true }).score;
    random += runEpisode(env, randomAgent, { greedy: true }).score;
  }
  assert.ok(learned / 30 > 8, `mean score ${learned / 30}`);
  assert.ok(learned > 5 * random + 30);
});

test('the Deep Q-Network learns Snake beyond random play', () => {
  const env = new Snake(10, 10, 11);
  const agent = new DQN({ seed: 11, hidden: [32], decay: 0.97, targetEvery: 100 });
  for (let i = 0; i < 150; i++) runEpisode(env, agent);
  let total = 0;
  for (let i = 0; i < 20; i++) total += runEpisode(env, agent, { greedy: true }).score;
  assert.ok(total / 20 > 3, `mean DQN score ${total / 20}`);
});
