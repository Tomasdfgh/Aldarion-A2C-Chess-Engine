# Aldarion: Actor-Critic, Reinforcement Learning Chess Engine

![356070291-1238b477-6651-4c25-8f51-3549290ad56d](https://github.com/user-attachments/assets/4a488daa-3fcf-4bdf-b92b-101eabec0b58)



<p align="center">
  <img src="https://github.com/Tomasdfgh/Aldarion-A2C-Chess-Engine/assets/86145397/44381ed4-ac65-4c96-8513-901336e4223c" alt="Aldarion Chess Engine" width="300">
</p>

## Introduction

Welcome to Aldarion, a chess engine trained using an adapted AlphaZero algorithm. Aldarion leverages an actor-critic model, consisting of a policy head for determining the next move and a value head for predicting the probability of winning from the current state. Additionally, it employs Monte Carlo Tree Search (MCTS) to predict the best possible moves after running 200 simulations for each move. This document explains how to set it up, train it and check that it is improving. Board encoding, the policy layout and the search are documented at the top of `src/agent/board.py` and `src/agent/mcts.py`.

## Setup Instruction

### Prerequisites
- Linux or WSL (Windows Subsystem for Linux)
- Miniconda or Anaconda installed
- (Optional) NVIDIA GPU for faster training

### Create and activate the Environment
```bash
conda env create -f environment.yml
conda activate aldarion
```

### Verify if GPUs are detectable
```bash
python -c "import torch; import chess; print('PyTorch version:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

## Training

Run everything from the project directory with the `aldarion` environment active.

```bash
scripts/start_training.sh     # start or resume all workers in a tmux session
scripts/watch.py              # live view of the run (Ctrl+C is safe)
scripts/stop_training.sh      # stop all workers
```

Three workers run at the same time and share files under `data/`:

| Worker | Command | What it does |
|---|---|---|
| Self-play | `python -m src.run self` | Plays games with the best model on all GPUs and saves the positions |
| Training | `python -m src.run opt` | Trains on a window of recent positions and saves a candidate every 250 steps |
| Evaluation | `python -m src.run eval` | Tests the newest candidate and promotes it if it is clearly better |

`python -m src.run init` creates the random first model and `python -m src.run status` shows
the models and the amount of data. All settings are in `src/config.py`.

### When is a candidate promoted?

1. It plays 400 games against the best model: 200 different openings, each with both colors.
   Its score has to be above 50% by 1.645 standard errors, which an equally strong candidate
   achieves about 5% of the time.
2. It must score above 50% in 200 games against a random older champion.

### Is it really improving?

Promotions alone do not prove progress. After each one the new champion therefore plays fresh
games against Stockfish limited to about 1320 Elo, the champion from 5 generations
earlier and the first trained champion. These are the `PROGRESS` lines in `logs/evaluation.log`.
Scores that stay around 50% against older generations mean the promotions are noise.

Run `scripts/get_stockfish.sh` once to download Stockfish. Its level is `progress_opponent` in
`src/config.py`; raise it once the score nears 80%. The rating is approximate, because Stockfish
gets a fixed small search per move and the network only 100 simulations.

For a full rating list of past champions and the fixed opponents:

```bash
python -m src.run tournament --champions 6 --games 100
```

Every match is recorded game by game in `logs/matches.jsonl`.

## Playing on Lichess

`scripts/uci.sh` runs Aldarion as a UCI engine (`--gen 36` for a fixed champion), which also
works in chess programs. On Lichess it plays through
[lichess-bot](https://github.com/lichess-bot-devs/lichess-bot), which needs its own environment
and is expected next to this project:

```bash
git clone https://github.com/lichess-bot-devs/lichess-bot.git ../lichess-bot
conda create -n lichess-bot python=3.11
~/miniconda3/envs/lichess-bot/bin/python -m pip install -r ../lichess-bot/requirements.txt
```

Create a token with only the `bot:play` permission on https://lichess.org/account/oauth/token.
It is a password: keep it out of the project. Then, once:

```bash
read -rs LICHESS_BOT_TOKEN && export LICHESS_BOT_TOKEN
# Irreversible, and only possible if the account has never played a game
curl -d '' https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $LICHESS_BOT_TOKEN"
```

`scripts/start_lichess.sh` starts the bot and Ctrl+C stops it. The generation, time controls and
challenges to other bots are set in `lichess/config.yml`. It plays on the CPU, which is as fast as
a GPU that is busy with training.

## Other commands

```bash
python -m src.view_game              # watch the best model play itself
python -m unittest discover tests    # run the tests
```

## Model

A residual network with 10 blocks of 128 filters, a convolutional policy head with 8x8x73
outputs and a value head. The input is 119 planes: the last 8 positions from the perspective
of the player to move, plus castling rights, en passant, color and move number.

This project is still in development.
