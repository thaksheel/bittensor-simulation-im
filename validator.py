# validator.py
from typing import List, Dict, Literal, Optional, Tuple
import numpy as np
import optuna
import copy

from miner import Miner
from utils import MLPConfigs
from models import BaseSentimentModel


class Validator:
    def __init__(
        self,
        reward_basis: int,
        sentences: List[str],
        y: np.ndarray,
        test_size: float,
    ):
        self.sentences = sentences
        self.y = y
        self.test_size = test_size
        self.reward_basis = reward_basis

        self.current_scores = None
        self.current_winner = None

    def score_miners(
        self,
        miners: List[Miner],
    ) -> List[Tuple]:
        scores: List[Tuple] = []
        for miner in miners:
            score = (
                (
                    self.evaluation(config=miner.current_config)
                    if miner.current_config
                    else None
                )
                if miner.alive
                else None
            )
            scores.append((miner.minerid, score))
        self.current_scores = scores
        return scores

    def evaluation(self, config: MLPConfigs):
        bsm = BaseSentimentModel(sentences=self.sentences, y=self.y)
        score = bsm.evaluate(config=config, test_size=self.test_size)
        return score

    def _sort(miner_scores: List[Tuple], ascending: bool = True):
        arr = copy.deepcopy(miner_scores)

        def _compare(a, b):
            if a is None and b is None:
                return False
            elif a is None:
                return False
            elif b is None:
                return True
            return a < b if ascending else a > b

        for i in range(1, len(arr)):
            key = arr[i]
            j = i - 1
            while j >= 0 and not _compare(arr[j], key):
                arr[j + 1] = arr[j]
                j -= 1
            arr[j + 1] = key
        return arr

    def compute_rewards(
        self,
        incentive_scheme: Literal["winner_take_all", "top_n", "weighted"],
        scores: List[Tuple] = None,
        top_n: int = 3,
        score_direction: Literal["min", "max"] = "min",
    ) -> List[Tuple]:
        # TODO: find a better way to handle miner.die where scores=None
        scores = self.current_scores if scores is None else scores
        if incentive_scheme == "winner_take_all":
            sorted_scores = sorted(
                scores,
                key=lambda x: (x[1] is None, x[1]),
                reverse=False if score_direction == "min" else True,
            )
            winners = np.array([ms[0] for ms in sorted_scores])
            self.current_winner = winners[0]
            rewards = [
                (
                    (miner_id, self.reward_basis)
                    if miner_id == self.current_winner
                    else (miner_id, 0)
                )
                for miner_id, _ in sorted_scores
            ]
        elif incentive_scheme == "top_n":
            miners_scores_arr = [(i, s) for i, s in enumerate(scores) if s is not None]
            sorted_miners_scores = sorted(
                miners_scores_arr, key=lambda x: x[1], reverse=False
            )
            _rewards = [
                (k, self.reward_basis / top_n) if k < top_n else 0
                for k, _ in enumerate(sorted_miners_scores)
            ]
            rewards = [0] * len(scores)
            for reward in _rewards:
                if isinstance(reward, tuple):
                    rewards[reward[0]] = reward[1]
            self.current_winner = sorted_miners_scores[0][0]
        elif incentive_scheme == "weighted":
            sumtoone_scores = [
                (idx, score / sum(s or 0 for s in scores))
                for idx, score in enumerate(scores)
                if score
            ]
            _rewards = [
                (minerid, self.reward_basis * r) for minerid, r in sumtoone_scores
            ]
            rewards = [0] * len(scores)
            for reward in _rewards:
                if isinstance(reward, tuple):
                    rewards[reward[0]] = reward[1]
            self.current_winner = sumtoone_scores[0][0]
        return rewards

    def score_reward_miners(
        self,
        miners: List[Miner],
        incentive_scheme: Literal["winner_take_all", "top_n", "weighted"],
        top_n: int = 3,
    ):
        scores = self.score_miners(miners=miners)
        rewards = self.compute_rewards(
            incentive_scheme=incentive_scheme, scores=scores, top_n=top_n
        )
        return rewards

    def objective(self, trial: optuna.Trial):
        hidden_layer_sizes = trial.suggest_categorical(
            "hidden_layer_sizes",
            [(64, 64), (128, 64), (128, 128), (256, 128, 64), (512, 256, 128)],
        )
        activation = trial.suggest_categorical(
            "activation", ["relu", "tanh", "logistic", "identity"]
        )
        solver = trial.suggest_categorical("solver", ["adam", "sgd", "lbfgs"])
        learning_rate_init = trial.suggest_float(
            "learning_rate_init", 1e-4, 5e-2, log=True
        )
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64, 128])
        alpha = trial.suggest_float("alpha", 1e-5, 1e-2, log=True)
        max_iter = trial.suggest_int("max_iter", 100, 400)

        config = MLPConfigs(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            learning_rate_init=learning_rate_init,
            batch_size=batch_size,
            alpha=alpha,
            max_iter=max_iter,
        )
        bsm = BaseSentimentModel(sentences=self.sentences, y=self.y)
        score = bsm.evaluate(config=config, test_size=0.2)
        return score

    def grid_search(self, n_trials=50):
        study = optuna.create_study(direction="minimize")
        study.optimize(self.objective, n_trials=n_trials)
        return study.best_params, study.best_value


if __name__ == "__main__":
    validator = Validator(
        reward_basis=30,
        sentences=None,
        y=None,
        test_size=0.2,
    )
    scores = [
        (idx, s) for idx, s in enumerate([100, 0, -20, 30, 500, 5, None, 5, 5, 50])
    ]
    print(scores)
    # for scheme in ["winner_take_all", "top_n", "weighted"]:
    for scheme in ["winner_take_all"]:
        rewards = validator.compute_rewards(
            incentive_scheme=scheme,
            top_n=3,
            scores=scores,
            score_direction="max",
        )
        rewards_str = [f"{x[0]}, {x[1]:.3f}" for x in rewards]
        print(f"reward_type={scheme}   rewards={rewards_str}")
    print("END")

    # Checkpoint: winner-take-all min direction working but not all the others. I need to test and create detailed code instead of comprehension to account for those details. But I implemented a List[Tuple] for scores and rewards outputs to track minder_id and values properly. This could be a dictionary actually.
