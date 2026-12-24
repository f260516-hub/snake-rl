// Snake environment with a reinforcement-learning interface: reset() -> state, step(action) -> {state, reward, done}.
// Actions are relative to the current heading: 0 = straight, 1 = turn right, 2 = turn left.

export const DIRS = [[1, 0], [0, 1], [-1, 0], [0, -1]]; // right, down, left, up (clockwise)

export function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => { s = (s + 0x6d2b79f5) >>> 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export class Snake {
  constructor(w = 12, h = 12, seed = 1) {
    this.w = w; this.h = h; this.random = rng(seed);
    this.reset();
  }

  reset() {
    const cx = Math.floor(this.w / 2), cy = Math.floor(this.h / 2);
    this.body = [[cx, cy], [cx - 1, cy], [cx - 2, cy]];
    this.dir = 0;
    this.score = 0;
    this.steps = 0;
    this.sinceFood = 0;
    this.done = false;
    this.placeFood();
    return this.state();
  }

  placeFood() {
    const free = [];
    const occupied = new Set(this.body.map(([x, y]) => y * this.w + x));
    for (let i = 0; i < this.w * this.h; i++) if (!occupied.has(i)) free.push(i);
    if (!free.length) { this.food = null; return; }
    const i = free[Math.floor(this.random() * free.length)];
    this.food = [i % this.w, Math.floor(i / this.w)];
  }

  collides([x, y], ignoreTail = true) {
    if (x < 0 || y < 0 || x >= this.w || y >= this.h) return true;
    const body = ignoreTail ? this.body.slice(0, -1) : this.body;
    return body.some(([bx, by]) => bx === x && by === y);
  }

  // 11 features: danger straight/right/left, heading (4, one-hot), food left/right/up/down.
  state() {
    const [hx, hy] = this.body[0];
    const ahead = (d) => [hx + DIRS[d][0], hy + DIRS[d][1]];
    const right = (this.dir + 1) % 4, left = (this.dir + 3) % 4;
    const f = this.food || [hx, hy];
    return [
      +this.collides(ahead(this.dir)), +this.collides(ahead(right)), +this.collides(ahead(left)),
      +(this.dir === 0), +(this.dir === 1), +(this.dir === 2), +(this.dir === 3),
      +(f[0] < hx), +(f[0] > hx), +(f[1] < hy), +(f[1] > hy),
    ];
  }

  step(action) {
    if (this.done) throw new Error('episode is over; call reset()');
    if (action === 1) this.dir = (this.dir + 1) % 4;
    else if (action === 2) this.dir = (this.dir + 3) % 4;
    const [hx, hy] = this.body[0];
    const head = [hx + DIRS[this.dir][0], hy + DIRS[this.dir][1]];
    this.steps++; this.sinceFood++;
    const eats = this.food && head[0] === this.food[0] && head[1] === this.food[1];
    if (this.collides(head, !eats)) { this.done = true; return { state: this.state(), reward: -10, done: true }; }
    this.body.unshift(head);
    let reward = 0;
    if (eats) { this.score++; this.sinceFood = 0; reward = 10; this.placeFood(); if (!this.food) this.done = true; }
    else this.body.pop();
    // Starvation limit stops agents that learn to circle forever.
    if (this.sinceFood > 100 * this.body.length) { this.done = true; reward = -10; }
    return { state: this.state(), reward, done: this.done };
  }
}

export const stateKey = (s) => s.reduce((k, b, i) => k | (b << i), 0);
