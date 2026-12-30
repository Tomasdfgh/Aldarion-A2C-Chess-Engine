# Aldarion: Actor-Critic, Reinforcement Learning Chess Engine

![356070291-1238b477-6651-4c25-8f51-3549290ad56d](https://github.com/user-attachments/assets/4a488daa-3fcf-4bdf-b92b-101eabec0b58)



<p align="center">
  <img src="assets/logo.png" alt="Aldarion Chess Engine" width="300">
</p>

## Introduction

Welcome to Aldarion, a chess engine trained using an adapted AlphaZero algorithm. Aldarion leverages an actor-critic model, consisting of a policy head for determining the next move and a value head for predicting the expected result from the current state, from -1 (loss) to +1 (win). Additionally, it employs Monte Carlo Tree Search (MCTS) to find the best move: with 200 simulations per move in self-play, 100 in evaluation games and as many as the clock allows on Lichess. This document explains how to set it up, train it and check that it is improving. Board encoding, the policy layout and the search are documented at the top of `src/agent/board.py` and `src/agent/mcts.py`.

## Training progress

![Elo by training step](docs/figures/elo_by_step.png)

Every champion's Elo, fitted to all progress-check games at once (fresh games against Stockfish, a material-counting player and earlier champions, never the promotion matches, which only count after a good result), with Stockfish limited to 2000 pinned at 2000. Most of the climb happened in the first 40,000 steps, which the log axis spreads out:

![Elo by training step, log axis](docs/figures/elo_by_step_log.png)

![Policy loss](docs/figures/policy_loss.png)

![Value loss](docs/figures/value_loss.png)

The value loss on all steps (`docs/figures/value_loss_log.png`) also shows the first hours, when the network memorized games from a window that was far too small. Portrait versions of every chart are in `docs/figures/`. To redraw them from the logs:

```bash
python scripts/progress_data.py     # logs -> docs/progress.json
python scripts/plot_progress.py     # docs/progress.json -> docs/figures/*.png (needs matplotlib)
```

## Setup Instruction

### Prerequisites
- Linux or WSL (Windows Subsystem for Linux)
- Miniconda or Anaconda installed
- (Optional) NVIDIA GPU for faster training

### Create and activate the Environment
```bash
conda env create -f environment.yml
conda activate aldarion311
```

### Verify if GPUs are detectable
```bash
python -c "import torch; import chess; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Training

Run everything from the project directory with the `aldarion311` environment active.

```bash
scripts/start_training.sh     # start or resume all workers in a tmux session
scripts/watch.py              # live view of the run (Ctrl+C is safe)
scripts/stop_training.sh      # stop all workers
```

Three workers run at the same time and share files under `data/`:

| Worker | Command | What it does |
|---|---|---|
| Self-play | `python -m src.run self` | Plays games with the best model on all GPUs and saves the positions |
| Training | `python -m src.run opt` | Trains on a window of recent positions and saves a candidate every 2000 steps |
| Evaluation | `python -m src.run eval` | Tests the newest candidate and promotes it if it is clearly better |

`python -m src.run init` creates the random first model and `python -m src.run status` shows
the models and the amount of data. All settings are in `src/config.py`.

Positions that leave the training window (`data/training_data/`) move to `data/training_archive/`,
which keeps the latest 100 million, about 6 GB. Training does not read the archive. It is there to
give a new network, for example a bigger one, more games to start from.

### When is a candidate promoted?

1. It plays 400 games against the best model: 200 different openings, each with both colors.
   Its score has to be above 50% by 1.645 standard errors, which an equally strong candidate
   achieves about 5% of the time.
2. Optionally, with `regression_check` in `src/config.py`, it must also score above 50% in 200
   games against a random older champion. This is off: every candidate that passed the first
   test passed this one too.

### Is it really improving?

Promotions alone do not prove progress. After each one the new champion therefore plays fresh
games against Stockfish limited to about 2200 Elo and the champion from 5 generations
earlier. These are the `PROGRESS` lines in `logs/evaluation.log`.
Scores that stay around 50% against older generations mean the promotions are noise.

Run `scripts/get_stockfish.sh` once to download Stockfish. Its level is `progress_opponent` in
`src/config.py`; raise it once the score nears 80%. The rating is approximate, because Stockfish
gets a fixed small search per move and the network only 100 simulations.

For a full rating list of past champions and two simple fixed opponents, one that plays random
moves and one that only counts material:

```bash
python -m src.run tournament --champions 6 --games 100
```

Every match is recorded game by game in `logs/matches.jsonl`.

## Playing on Lichess

`scripts/uci.sh` runs Aldarion as a UCI engine (`--gen 36` for a fixed champion), which also
works in chess programs. On Lichess it plays through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), which runs in
the same environment and is expected next to this project:

```bash
git clone https://github.com/lichess-bot-devs/lichess-bot.git ../lichess-bot
```

Create a token with only the `bot:play` permission on https://lichess.org/account/oauth/token.
It is a password: keep it out of the project. Then, once:

```bash
read -rs LICHESS_BOT_TOKEN && export LICHESS_BOT_TOKEN
# Irreversible, and only possible if the account has never played a game
curl -d '' https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $LICHESS_BOT_TOKEN"
```

`scripts/start_lichess.sh` starts the bot and Ctrl+C stops it. Every game uses the latest champion,
and when idle the bot challenges other bots to rated bullet, blitz, rapid and classical games. Both
can be changed in `lichess/config.yml`, like the time controls. It searches on the second GPU and
evaluates 32 positions per network call. That makes the search slightly worse per position (a
virtual loss steers each batch to different positions before their results are known), but about
15 times faster: with 1 second per move it won 90.5% of 100 games against the search that
evaluates one position at a time on the CPU. `scripts/compare_search.py` runs such tests.

To start it at boot and restart it after a crash, run this once instead. It stores the token in
`~/.config/aldarion/lichess.env`, readable only by you:

```bash
scripts/install_lichess_service.sh
systemctl --user restart aldarion-lichess    # after changing lichess/config.yml
systemctl --user stop aldarion-lichess       # until the next boot
systemctl --user disable aldarion-lichess    # no longer start at boot
tail -f logs/lichess.log                     # what it is doing
```

Training is not a service and is always started by hand.

## Other commands

```bash
python -m src.view_game              # watch the best model play itself
python -m unittest discover tests    # run the tests
```

## Model

A residual network with 15 blocks of 192 filters (10 of 128 until gen 100), a convolutional policy head with 8x8x73
outputs and a value head. The input is 119 planes: the last 8 positions from the perspective
of the player to move, each with its repetition count and 50-move counter, plus castling rights,
en passant, color and move number.

This project is still in development.
