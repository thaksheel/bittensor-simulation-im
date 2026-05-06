# miner.py
from typing import Literal, List, Optional
import numpy as np
from dataclasses import dataclass
import os

from utils import MLPConfigs
from models import BaseSentimentModel
from prompts import Prompt
from openai_request import fetch_response


@dataclass
class PerformanceHistory:
    config: MLPConfigs
    reward: float
    cost: float
    score: float


class Miner:
    def __init__(
        self,
        minerid: int,
        personality: Literal["very_op", "op", "n", "pes", "very_pes"],
        cost_basis: float,
        client_key: str,
        budget: int = 150, 
        seed: int = 42,
        expensive: Literal["low", "mid", "high"] = "mid",
        test_size: float = 0.2,
        display: bool = False 
    ):
        # self.budget = budget
        self.minerid = minerid
        self.personality = personality
        self.expensive = expensive
        self.cost_basis = cost_basis
        self.client_key = client_key
        self.test_size = test_size
        self.seed = seed
        self.display = display

        self.alive: bool = True
        # TODO: add a seed for each miner
        self.configs: List[MLPConfigs] = [
            MLPConfigs(
                hidden_layer_sizes=(int(np.random.choice([16, 64, 128, 256]))),
                activation=np.random.choice(["relu", "identity", "logistic", "tanh"]),
                solver=np.random.choice(["lbfgs", "sgd", "adam"]),
                learning_rate_init=float(np.random.choice([0.0005, 0.005, 0.05])),
                batch_size=int(np.random.choice([8, 16, 32, 64])),
                alpha=0.0005,
                max_iter=int(np.random.choice([50, 100, 125, 150])),
            )
        ]
        self.performances: List[PerformanceHistory] = [
            PerformanceHistory(
                config=self.configs[-1],
                reward=budget,
                cost=0,
                score=1,
            )
        ]

        # currents
        self.current_reward = None
        self.current_config = None
        self.current_cost = (None,)
        self.current_performance = None
        self.current_score = None
        self.exit_reasoning = None

    def find_cost(
        self,
        epsi: float = 1e1,
        sd: int = 10,
    ):
        if self.expensive == "high":
            mean = self.cost_basis * 1.5
        elif self.expensive == "mid":
            mean = self.cost_basis
        elif self.expensive == "low":
            mean = self.cost_basis / 2
        cost_normal_dist = np.random.normal(loc=mean, scale=sd, size=1)[0]

        return cost_normal_dist if cost_normal_dist > 0 else epsi

    def get_tradeoff(self, reward: float, sd: int = 10):
        cost = self.find_cost(epsi=10, sd=sd)
        profit = reward - cost
        return reward, cost, profit

    def update_performance(self, config, reward, cost, score):
        per = PerformanceHistory(
            config=config, reward=reward, cost=cost, score=score)
        self.performances.append(per)
        return per 

    def get_prompt(
        self,
        prev_winner: int,
        prompt_type: Literal["full", "user", "sys"],
    ):
        prompt = Prompt(
            minerid=self.minerid,
            personality=self.personality,
            reward=self.performances[-1].reward,
            cost=self.performances[-1].cost,
            revenue=self.get_revenue(),
            prev_config=self.configs[-1].__str__(),
            prev_winner=prev_winner,
        )
        if prompt_type == "full":
            return prompt.get_prompt()
        elif prompt_type == "sys":
            return prompt.get_sys_prompt()
        elif prompt_type == "user":
            return prompt.get_user_prompt()

    def update_config(self, config: MLPConfigs):
        self.configs.append(config)
        return self

    def get_revenue(self):
        if self.configs:
            revenue = np.array([per.reward - per.cost for per in self.performances])
            return revenue.sum()
        else:
            return 0

    def run_evaluation(self, sentences: List[str], y: np.ndarray, config: MLPConfigs):
        bsm = BaseSentimentModel(sentences=sentences, y=y)
        score = bsm.evaluate(config=config, test_size=self.test_size)
        return score

    def next_proposal(self, prev_winner: int) -> Optional[MLPConfigs]:
        params = fetch_response(
            client_key=self.client_key,
            user_prompt=self.get_prompt(prev_winner=prev_winner, prompt_type="user"),
            sys_prompt=self.get_prompt(prev_winner=prev_winner, prompt_type="sys"),
        )

        if params.continue_competition is False:
            self.alive = False
            self.exit_reasoning = params.exit_reasoning
            self.current_config = None
            return None
        else:
            config = MLPConfigs(
                hidden_layer_sizes=params.hidden_layer_sizes,
                activation=params.activation,
                solver=params.solver,
                learning_rate_init=params.learning_rate_init,
                batch_size=params.batch_size,
                alpha=params.alpha,
                max_iter=params.max_iter,
            )
            self.configs.append(config)
            self.current_config = config
            return config

    def score_round(
        self,
        sentences: List[str],
        y: np.ndarray,
        prev_winner: int,
    ) -> Optional[float]:
        # TODO: move to validator 
        if self.display:
            print(f"    >>miner{self.minerid} generating next proposal")
        proposal = (
            self.next_proposal(prev_winner=prev_winner)
            if self.alive is not False
            else None
        )
        if self.display and self.alive: 
            print(f"    >>miner{self.minerid} evaluating configs with hidden_layer={proposal.hidden_layer_sizes}")
        self.current_score = (
            self.run_evaluation(sentences=sentences, y=y, config=proposal)
            if proposal is not None
            else None
        )
        return self.current_score

    def update_round_data(
        self,
        reward,
        score, 
    ):
        self.current_score = score 
        self.current_reward = reward 
        if self.alive: 
            self.current_cost = self.find_cost(epsi=10, sd=10)
        else: 
            self.current_cost = 0
        self.current_performance = self.update_performance(
            config=self.current_config, reward=reward, cost=self.current_cost, score=self.current_score
        )
        return self 


if __name__ == "__main__":
    miner = Miner(
        minerid=10,
        personality="n",
        cost_basis=100,
        client_key=os.getenv("OPENAI_API_KEY"),
    )
    proposal = miner.next_proposal(prev_winner=12)
    print(proposal)

    print("END")
