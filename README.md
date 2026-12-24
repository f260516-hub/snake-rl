# Snake RL

**Watch an AI learn to play Snake, live in your browser.** It starts out moving at random and, game by game, learns to chase food and avoid walls and its own tail. Two learning algorithms are implemented from scratch, including a neural network with backpropagation and the Adam optimiser.

**Open it:** https://f260516-hub.github.io/snake-rl/ (press Train, then Watch it play)

## What's inside

- **Environment** (`src/snake.js`): Snake with a reinforcement-learning interface. The agent sees 11 binary features (danger straight / right / left, heading, food direction), chooses straight, right or left, and gets +10 for food and −10 for dying; a starvation limit stops endless circling.
- **Tabular Q-learning** (`QLearner`): the classic update Q(s,a) ← Q(s,a) + α (r + γ max Q(s',·) − Q(s,a)) with ε-greedy exploration that decays per game.
- **Deep Q-Network** (`DQN`, after Mnih et al., 2015): a neural network replaces the table, trained on random minibatches from an **experience replay** buffer against a **target network** that is synced every 150 updates. Only the chosen action's output receives an error signal (masked loss).
- **Neural network** (`src/nn.js`): fully connected layers, ReLU, He initialisation, mean squared error, backpropagation and **Adam**, all in plain JavaScript.
- **The page** trains in fast-forward without freezing (time-budgeted training per frame), plots every game's score with a 50-game moving average, shows the exploration rate and training loss, and draws the agent's current estimate for each move as bars. You can also play yourself with the arrow keys.

## Tests

`npm test` runs 7 tests (about 6 seconds):

- game mechanics: moving, turning, eating, growing, dying; entering the cell the tail is leaving is legal
- state features report danger and food direction correctly
- **backpropagation matches finite-difference gradients** to 1e-5
- the network learns XOR with Adam
- **tabular Q-learning, after 400 games, averages over 8 points per game** and beats random play by a wide margin
- **the Deep Q-Network, after 150 games, averages over 3 points per game** (random play averages well under 1)

## Run locally

```bash
python3 -m http.server 8000   # open http://localhost:8000
npm test
```

## Built with AI

This project was built openly with AI.

- **Aoun** chose the project, set the goals (real reinforcement learning, a neural network written from scratch, visible learning in a browser link, tests that prove it learns) and directs the work.
- **Claude** (Anthropic's AI assistant) wrote the code, the tests and this README.
- Tests run on every push with GitHub Actions.

## License

MIT
