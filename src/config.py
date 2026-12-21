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
        self.blocks = 10
        self.filters = 128


class TrainerConfig:

    def __init__(self):
        self.device = 'cuda:0'
        self.batch_size = 1024
        self.lr = 0.02
        self.warmup_steps = 300
        self.momentum = 0.9
        self.weight_decay = 1e-4
        self.loss_weights = [1.0, 1.0]      # [policy, value]
        self.ema_decay = 0.995              # candidates are a running average of the weights

        self.min_data_size_to_learn = 50000
        self.dataset_size = 1500000         # positions kept on disk and in memory
        self.archive_size = 50000000        # older positions kept on disk only, about 3 GB
        self.min_window = 1000000           # the window grows from here ...
        self.window_fraction = 0.5          # ... to this share of all positions ever played
        # How often each new position is trained on. All positions of a game share one result,
        # so higher values make the value head memorize games: at 1.0 it was already worse on
        # held-out games than guessing the average, with no gain for the policy.
        self.samples_per_position = 0.25
        self.steps_per_candidate = 250


class SelfPlayConfig:

    def __init__(self):
        self.processes = 28                 # spread evenly over the GPUs
        self.games_per_process = 128        # played at the same time, in two batches
        self.simulation_num_per_move = 200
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
        # A candidate must also not lose to one random older champion.
        self.regression_game_num = 200
        self.progress_game_num = 200        # per opponent, after every promotion
        # Fixed opponent for the progress checks. Raise the Elo once the score nears 80%.
        self.progress_opponent = 'stockfish-1320'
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
