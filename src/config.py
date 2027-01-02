"""
Configuration for Aldarion. Every setting here is used; change it here, nowhere else.
"""
import os


class Config:

    def __init__(self, data_dir=None):
        self.model = ModelConfig()
        self.trainer = TrainerConfig()
        self.selfplay = SelfPlayConfig()
        self.eval = EvaluateConfig()
        self.resource = ResourceConfig(data_dir)


class ModelConfig:

    def __init__(self):
        # Only used to start from nothing; otherwise the size comes from the saved weights.
        # 10x128 until gen 100, when it stopped improving. A 15x192 network trained from scratch
        # on the newest 50M positions (scripts/train_bigger_network.py) beat it by 72 Elo.
        self.blocks = 15
        self.filters = 192


class TrainerConfig:

    def __init__(self):
        self.device = 'cuda:0'
        self.batch_size = 1024
        # 0.02 until step 122000, when the loss had been flat for about 10 hours, then 0.002.
        # 0.02 again from step 354000 to 364000 (after gen 108): candidates fell to 30-40% and
        # the loss settled higher (1.995 vs 1.951), so back to 0.002 to see if that stretch helped.
        self.lr = 0.002
        self.warmup_steps = 300
        self.momentum = 0.9
        self.weight_decay = 1e-4
        self.loss_weights = [1.0, 1.0]      # [policy, value]
        self.ema_decay = 0.995              # candidates are a running average of the weights

        self.min_data_size_to_learn = 50000
        # Positions kept on disk and in memory, about 12 hours of self-play and 32 GB of RAM. With
        # only 1.5 million (45 minutes) the network stopped improving: a fresh one trained on 24
        # million saved positions beat the champion by about 150 Elo.
        self.dataset_size = 24000000
        self.archive_size = 100000000       # older positions kept on disk only, about 6 GB
        self.min_window = 1000000           # the window grows from here ...
        self.window_fraction = 0.5          # ... to this share of all positions ever played
        # How often each new position is trained on. All positions of a game share one result,
        # so with a small window higher values make the value head memorize games (at 1.0 with
        # 1.5 million positions it did worse than guessing the average). With 24 million, the
        # test networks trained on each position 2 to 6 times without that problem.
        # 3.0 from step 374000 to 416000 gave candidates more often but no strength, while the
        # value loss on training games fell and on unseen games did not.
        self.samples_per_position = 2.0
        self.steps_per_candidate = 2000      # about every 30 minutes
        # Value target: (1 - w) * game result + w * the search's value of its best move, on
        # positions from a full search (see SelfPlayConfig.playout_cap). The game result gives
        # every position of a game the same noisy label; the search value is less noisy but
        # only as good as the search. 0 trains on the game result only (as before step 462000).
        # Older data has no search value and always uses the game result.
        self.value_q_weight = 0.5


class SelfPlayConfig:

    def __init__(self):
        # Fewer processes with more games each give the GPU larger batches. With 20x256 at 100 W,
        # scripts/bench_selfplay.py measured these evaluations/s on warm GPUs: 28 processes with
        # 128 games 15,900 (the setting before), 14 with 256 and compiled 20,300, 8 with 448 and
        # compiled 18,500. Measure again after changing the network size.
        self.processes = 14                 # spread evenly over the GPUs
        self.games_per_process = 256        # played at the same time, in two batches
        self.compile_network = True         # torch.compile, see agent/evaluator.py
        self.simulation_num_per_move = 200    # 400 from gen 96 to 98 promoted 4x less often, with no gain
        # Playout cap randomization (KataGo): a share of moves get a full search and become
        # policy targets; the others get a fast search without noise that only picks the move
        # and trains the value head. With tree reuse this costs about 6% more network evaluations
        # per move than 200 on every move (169 vs 159 with a fake network; 600 would be 187),
        # for policy targets from 2.5x deeper searches and about as many games per hour.
        # Off: every move gets simulation_num_per_move and is a policy target (as before gen 111).
        self.playout_cap = True
        self.full_search_share = 0.25
        self.full_simulations = 500
        self.fast_simulations = 100
        # Forced playouts (KataGo), full searches only: every root move that has been visited
        # gets at least sqrt(k * prior * root visits) visits, so moves boosted by the noise are
        # really tried. The extra visits are pruned from the policy target again wherever the
        # move would not have been chosen without them. 0 turns both off.
        self.forced_playouts_k = 2.0
        # Resign when the value of the best move is below this for the side to move on two of
        # its moves in a row. In a share of games resigning is off, to count how often a side
        # that would have resigned did not lose. None turns resigning off.
        self.resign_threshold = -0.9
        self.resign_playthrough = 0.1
        self.c_puct = 1.5
        self.fpu_reduction = 0.2
        self.noise_eps = 0.25
        self.dirichlet_alpha = 0.3
        self.temperature = 1.0
        self.temperature_plies = 30         # the most visited move is played after this
        self.max_game_length = 400          # plies, then the game is a draw
        self.positions_per_file = 4000


class EvaluateConfig:

    def __init__(self):
        self.processes = 8
        self.game_num = 400
        self.simulation_num_per_move = 100
        self.c_puct = 1.5
        self.fpu_reduction = 0.2
        self.max_game_length = 400
        # Promote only if the score is above 50% by this many standard errors.
        # 1.645 promotes an equally strong candidate 5% of the time.
        self.promotion_z = 1.645
        # A candidate that passes plays as many games again on other openings, and is promoted
        # only if all of them together are above 50% by this many standard errors. Without it,
        # testing about 20 equal candidates per promotion made lucky promotions likely: gen 109
        # passed with 53.8% but scored 49.2% against gen 104.
        self.confirmation = True
        self.confirmation_z = 1.96
        # Optionally a candidate must also not lose to one random older champion. Off since gen 88:
        # all 88 candidates that beat the best model passed it, the lowest with 52.2%.
        self.regression_check = False
        self.regression_game_num = 200
        self.progress_game_num = 200        # per opponent, after every promotion
        # Fixed opponent for the progress checks. Raise the Elo once the score nears 80%.
        self.progress_opponent = 'stockfish-2200'   # 2000 until gen 102, which scored 83%
        self.max_archives = 10


class ResourceConfig:
    """File locations"""

    def __init__(self, data_dir=None):
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_dir = data_dir or os.path.join(self.project_dir, "data")

        self.model_dir = os.path.join(data_dir, "models")
        self.best_dir = os.path.join(self.model_dir, "best")
        self.best_weight_path = os.path.join(self.best_dir, "model_weight.pth")
        self.champion_dir = os.path.join(self.model_dir, "champions")
        self.candidate_dir = os.path.join(self.model_dir, "candidates")
        self.archive_dir = os.path.join(self.model_dir, "archive")
        self.trainer_state_path = os.path.join(self.model_dir, "trainer_state.pth")
        self.play_data_dir = os.path.join(data_dir, "training_data")
        self.play_archive_dir = os.path.join(data_dir, "training_archive")
        self.log_dir = os.path.join(self.project_dir, "logs") if data_dir.startswith(
            self.project_dir) else os.path.join(data_dir, "logs")
        self.match_log_path = os.path.join(self.log_dir, "matches.jsonl")

        for path in (self.best_dir, self.champion_dir, self.candidate_dir, self.archive_dir,
                     self.play_data_dir, self.play_archive_dir, self.log_dir):
            os.makedirs(path, exist_ok=True)
