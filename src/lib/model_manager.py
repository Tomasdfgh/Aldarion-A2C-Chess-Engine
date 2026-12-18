"""
Model files for Aldarion.

    best/         the model that self-play uses
    champions/    every model that was ever the best: gen_0000, gen_0001, ...
    candidates/   trained models waiting for evaluation
    archive/      the latest rejected candidates

All writes are atomic, so a reader sees either the old or the new file, never half of one.
"""
import glob
import logging
import os
import shutil

import torch

from src.agent.model import ChessNet, load_network

logger = logging.getLogger(__name__)


def atomic_save(obj, path):
    temporary = f"{path}.tmp{os.getpid()}"
    torch.save(obj, temporary)
    os.replace(temporary, path)


class ModelManager:

    def __init__(self, config):
        self.config = config
        self.resource = config.resource

    # -- best model ------------------------------------------------------------

    def has_best_model(self):
        return os.path.exists(self.resource.best_weight_path)

    def load_best_model(self):
        """Raises if the file cannot be read, so it is never mistaken for a missing model"""
        return load_network(self.resource.best_weight_path)

    def create_initial_best_model(self):
        """Create a random generation 0, unless there is a best model already"""
        if self.has_best_model():
            logger.info("Best model already exists, not creating a new one")
            return
        if self.get_champions():
            raise RuntimeError("best/ is empty but there are champions. Copy the latest champion "
                               "to best/model_weight.pth instead of starting over.")
        size = self.config.model
        self._install_best(ChessNet(size.blocks, size.filters).state_dict())
        logger.info("Created a random initial model")

    def promote(self, candidate_path):
        """Make a candidate the new best model and return its generation"""
        generation = self._install_best(load_network(candidate_path).state_dict())
        os.remove(candidate_path)
        return generation

    def _install_best(self, state):
        generation = len(self.get_champions())
        atomic_save(state, os.path.join(self.resource.champion_dir, f"gen_{generation:04d}.pth"))
        atomic_save(state, self.resource.best_weight_path)
        return generation

    def get_champions(self):
        """Paths of all champions, oldest first"""
        return sorted(glob.glob(os.path.join(self.resource.champion_dir, "gen_*.pth")))

    # -- candidates ------------------------------------------------------------

    def save_candidate(self, state, step):
        path = os.path.join(self.resource.candidate_dir, f"step_{step:08d}.pth")
        atomic_save(state, path)
        return path

    def get_candidates(self):
        """Paths of all waiting candidates, oldest first"""
        return sorted(glob.glob(os.path.join(self.resource.candidate_dir, "step_*.pth")))

    def archive(self, candidate_path):
        shutil.move(candidate_path,
                    os.path.join(self.resource.archive_dir, os.path.basename(candidate_path)))
        archived = sorted(glob.glob(os.path.join(self.resource.archive_dir, "step_*.pth")))
        for path in archived[:-self.config.eval.max_archives]:
            os.remove(path)
