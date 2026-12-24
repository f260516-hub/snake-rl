// A small fully connected neural network with ReLU hidden layers, mean squared error and Adam.
// Written for clarity; fast enough to train a Deep Q-Network on Snake in the browser.

export class MLP {
  constructor(sizes, random = Math.random) {
    this.sizes = sizes;
    this.W = []; this.b = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const fanIn = sizes[l], fanOut = sizes[l + 1], scale = Math.sqrt(2 / fanIn); // He initialisation
      this.W.push(Float64Array.from({ length: fanIn * fanOut }, () => (random() * 2 - 1) * scale * Math.sqrt(3)));
      this.b.push(new Float64Array(fanOut));
    }
    this.t = 0;
    this.m = this.W.map((w) => new Float64Array(w.length)); this.v = this.W.map((w) => new Float64Array(w.length));
    this.mb = this.b.map((b) => new Float64Array(b.length)); this.vb = this.b.map((b) => new Float64Array(b.length));
  }

  // Returns the activations of every layer (needed for backprop).
  forwardAll(x) {
    const acts = [Float64Array.from(x)];
    for (let l = 0; l < this.W.length; l++) {
      const inp = acts[l], nIn = this.sizes[l], nOut = this.sizes[l + 1], W = this.W[l], out = new Float64Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let s = this.b[l][j];
        for (let i = 0; i < nIn; i++) s += inp[i] * W[i * nOut + j];
        out[j] = l < this.W.length - 1 ? Math.max(0, s) : s;
      }
      acts.push(out);
    }
    return acts;
  }

  predict(x) { return this.forwardAll(x).at(-1); }

  // Gradients of 0.5 * sum(mask * (out - target)^2) over a batch. mask selects which outputs have targets.
  gradients(batch) {
    const gW = this.W.map((w) => new Float64Array(w.length)), gb = this.b.map((b) => new Float64Array(b.length));
    let loss = 0;
    for (const { x, target, mask } of batch) {
      const acts = this.forwardAll(x);
      let delta = new Float64Array(acts.at(-1).length);
      for (let j = 0; j < delta.length; j++) {
        const m = mask ? mask[j] : 1;
        delta[j] = m * (acts.at(-1)[j] - target[j]);
        loss += 0.5 * delta[j] * delta[j];
      }
      for (let l = this.W.length - 1; l >= 0; l--) {
        const nIn = this.sizes[l], nOut = this.sizes[l + 1], inp = acts[l], W = this.W[l];
        for (let i = 0; i < nIn; i++) for (let j = 0; j < nOut; j++) gW[l][i * nOut + j] += inp[i] * delta[j];
        for (let j = 0; j < nOut; j++) gb[l][j] += delta[j];
        if (l > 0) {
          const prev = new Float64Array(nIn);
          for (let i = 0; i < nIn; i++) {
            if (inp[i] <= 0) continue; // ReLU derivative
            let s = 0;
            for (let j = 0; j < nOut; j++) s += W[i * nOut + j] * delta[j];
            prev[i] = s;
          }
          delta = prev;
        }
      }
    }
    const n = batch.length;
    for (const g of [...gW, ...gb]) for (let k = 0; k < g.length; k++) g[k] /= n;
    return { gW, gb, loss: loss / n };
  }

  adam({ gW, gb }, lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8) {
    this.t++;
    const c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t;
    const upd = (p, g, m, v) => {
      for (let k = 0; k < p.length; k++) {
        m[k] = b1 * m[k] + (1 - b1) * g[k];
        v[k] = b2 * v[k] + (1 - b2) * g[k] * g[k];
        p[k] -= lr * (m[k] / c1) / (Math.sqrt(v[k] / c2) + eps);
      }
    };
    for (let l = 0; l < this.W.length; l++) { upd(this.W[l], gW[l], this.m[l], this.v[l]); upd(this.b[l], gb[l], this.mb[l], this.vb[l]); }
  }

  train(batch, lr) { const g = this.gradients(batch); this.adam(g, lr); return g.loss; }

  copyFrom(other) { other.W.forEach((w, l) => this.W[l].set(w)); other.b.forEach((b, l) => this.b[l].set(b)); }
}
