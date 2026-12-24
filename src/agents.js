// Two learning agents: tabular Q-learning and a Deep Q-Network (Mnih et al., 2015)
// with experience replay and a target network.
import { MLP } from './nn.js';
import { stateKey, rng } from './snake.js';

const argmax = (a) => a.reduce((bi, v, i) => (v > a[bi] ? i : bi), 0);

export class QLearner {
  constructor({ actions = 3, alpha = 0.1, gamma = 0.9, epsilon = 1, epsilonMin = 0.01, decay = 0.995, seed = 1 } = {}) {
    Object.assign(this, { actions, alpha, gamma, epsilon, epsilonMin, decay });
    this.Q = new Map();
    this.random = rng(seed);
  }
  q(s) { const k = stateKey(s); if (!this.Q.has(k)) this.Q.set(k, new Array(this.actions).fill(0)); return this.Q.get(k); }
  act(s, greedy = false) { return !greedy && this.random() < this.epsilon ? Math.floor(this.random() * this.actions) : argmax(this.q(s)); }
  learn(s, a, r, s2, done) {
    const q = this.q(s);
    const target = done ? r : r + this.gamma * Math.max(...this.q(s2));
    q[a] += this.alpha * (target - q[a]);
  }
  endEpisode() { this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.decay); }
}

export class DQN {
  constructor({ inputs = 11, actions = 3, hidden = [64], gamma = 0.9, lr = 1e-3, epsilon = 1, epsilonMin = 0.01, decay = 0.99,
    batch = 32, memory = 20000, targetEvery = 200, seed = 1 } = {}) {
    Object.assign(this, { actions, gamma, lr, epsilon, epsilonMin, decay, batchSize: batch, memorySize: memory, targetEvery });
    this.random = rng(seed);
    this.net = new MLP([inputs, ...hidden, actions], this.random);
    this.target = new MLP([inputs, ...hidden, actions], this.random);
    this.target.copyFrom(this.net);
    this.memory = [];
    this.updates = 0;
    this.lastLoss = 0;
  }
  act(s, greedy = false) { return !greedy && this.random() < this.epsilon ? Math.floor(this.random() * this.actions) : argmax(Array.from(this.net.predict(s))); }
  remember(s, a, r, s2, done) {
    if (this.memory.length >= this.memorySize) this.memory[Math.floor(this.random() * this.memorySize)] = { s, a, r, s2, done };
    else this.memory.push({ s, a, r, s2, done });
  }
  // One gradient step on a random minibatch; targets come from the slowly updated target network.
  replay() {
    if (this.memory.length < this.batchSize) return 0;
    const batch = [];
    for (let k = 0; k < this.batchSize; k++) {
      const { s, a, r, s2, done } = this.memory[Math.floor(this.random() * this.memory.length)];
      const target = new Array(this.actions).fill(0), mask = new Array(this.actions).fill(0);
      target[a] = done ? r : r + this.gamma * Math.max(...this.target.predict(s2));
      mask[a] = 1;
      batch.push({ x: s, target, mask });
    }
    this.lastLoss = this.net.train(batch, this.lr);
    if (++this.updates % this.targetEvery === 0) this.target.copyFrom(this.net);
    return this.lastLoss;
  }
  learn(s, a, r, s2, done) { this.remember(s, a, r, s2, done); this.replay(); }
  endEpisode() { this.epsilon = Math.max(this.epsilonMin, this.epsilon * this.decay); }
}

// Play one episode, learning as we go unless `greedy`.
export function runEpisode(env, agent, { greedy = false, maxSteps = 5000 } = {}) {
  let s = env.reset(), total = 0;
  for (let t = 0; t < maxSteps; t++) {
    const a = agent.act(s, greedy);
    const { state, reward, done } = env.step(a);
    if (!greedy) agent.learn(s, a, reward, state, done);
    total += reward; s = state;
    if (done) break;
  }
  if (!greedy) agent.endEpisode();
  return { score: env.score, steps: env.steps, reward: total };
}
