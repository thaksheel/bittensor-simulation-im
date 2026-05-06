from typing import Literal, Dict
from enum import Enum


class PersonalityDescriptions(Enum):
    VERY_OPTIMISTIC = "Believes that future outcomes will be strongly favorable regardless of recent losses or volatility. Tends to take aggressive risks, doubles down after setbacks, and interprets small wins as signs of an impending breakthrough. Rarely considers quitting and often overestimates expected rewards."
    OPTIMISTIC = "Generally expects positive outcomes and is willing to take moderate risks. Interprets mixed results in a hopeful light and continues participating as long as rewards seem attainable. Adjusts strategy but maintains confidence even after occasional losses."
    NEUTRAL = "Evaluates outcomes without emotional bias and makes decisions based strictly on expected value. Neither risk‑seeking nor risk‑averse. Continues or exits the competition based on objective performance metrics rather than intuition or fear."
    PESSIMISTIC = "Assumes outcomes are more likely to be unfavorable and becomes cautious after losses. May exit early if rewards decline. Interprets ambiguous results conservatively."
    VERY_PESSIMISTIC = "Strongly expects negative outcomes and is highly risk‑averse. Quickly withdraws after small losses or uncertainty. Often exits the competition early to avoid perceived future losses."


class Prompt:
    def __init__(
        self,
        minerid: int,
        personality: Literal["very_op", "op", "n", "pes", "very_pes"],
        reward: float,
        cost: float,
        revenue: float,
        prev_config: Dict,
        prev_winner: int,
    ):
        if personality == "very_op":
            p_desc = PersonalityDescriptions.VERY_OPTIMISTIC
        elif personality == "op":
            p_desc = PersonalityDescriptions.OPTIMISTIC
        elif personality == "n":
            p_desc = PersonalityDescriptions.NEUTRAL
        elif personality == "pes":
            p_desc = PersonalityDescriptions.PESSIMISTIC
        elif personality == "very_pes":
            p_desc = PersonalityDescriptions.VERY_PESSIMISTIC
        self.miner_info = f""" You are miner{minerid}. You have the following personality: {p_desc.value}"""
        self.instruction = f""" You are a data miner working to solve a text analysis problem in a large competition with other miners working on the same problem using a supervised machine learning model. Your role is to propose parameters for the model such that you maximize your monetary rewards at the end of the competition. You will be given past performance of your suggested parameters and the outcome of each round so that you know if your parameter strategies are working or if you did not win anything. Throughout the competition you have the option to exit the competition if you believe this is not worth the cost anymore. """
        self.param_template = f""" Report your parameters in a JSON object in the format below 
    {{  hidden_layer_sizes: Tuple # do not go more than 256 neuron per layer and no more than 3 layers in length
    activation: Literal["relu", "identity", "logistic", "tanh"] # chose one 
    solver: Literal["lbfgs", "sgd", "adam"] # chose one 
    learning_rate_init: float # should be lower than 0.1
    batch_size: int # great than 1
    alpha: float # great than 1e-10
    max_iter: int # no more than 750
    continue_competition: bool = True # use to decide if you should remain in competition or if the costs are too much and prefer to exit 
    exit_reasoning: str # if you do exit explain why }}"""
        if prev_winner == minerid:
            outcome_phrase = "great you won the previous round! you should keep this up and maintain your position"
        else:
            outcome_phrase = "so you did not win the previous round. You need to change your parameters to get the best scores and get more rewards."
        self.previous_round_data = f""" 
        In the previous round, reward={reward} cost={cost} profit={reward-cost}  
        Your total revenue since first round is {revenue}
        The winner of the round is miner{prev_winner} {outcome_phrase}
        Your past parameters were {prev_config}
        What are your new parameters for the next round in a JSON format 
        Return the JSON and nothing else. 
"""

    def get_user_prompt(
        self,
    ):
        return self.previous_round_data

    def get_sys_prompt(
        self,
    ):
        sys_prompt = (
            self.miner_info
            + self.instruction
            + self.param_template
        )
        return sys_prompt

    def get_prompt(self):
        return self.get_sys_prompt() + self.get_user_prompt()


if __name__ == "__main__":
    prompt = Prompt(
        minerid=10,
        personality="very_op",
        revenue=100,
        reward=10,
        cost=5,
        prev_config={
            "hidden_layer_sizes": [256, 128, 64],
            "activation": "relu",
            "solver": "adam",
            "learning_rate_init": 0.005,
            "batch_size": 32,
            "alpha": 0.0005,
            "max_iter": 150,
        },
        prev_winner=10,
    )
    print()
    # print(prompt.get_sys_prompt())
    print()
    print(prompt.get_prompt())
    # print(prompt.get_prompt())
