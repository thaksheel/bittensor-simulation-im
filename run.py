import pandas as pd
import numpy as np
import os
import time 

from miner import Miner

SEED = 42
durations = [time.time()]

rounds, num_miners, repetition = 30, 5, 50
df = pd.read_csv("./data/cq_P1.csv")
df_P1 = df.sample(n=200, random_state=SEED)
personalities = ["very_op", "op", "n", "pes", "very_pes"]
miners: list[Miner] = [
    Miner(
        minerid=i,
        personality=personalities[i],
        cost_basis=20,
        client_key=os.getenv("OPENAI_API_KEY"),
    )
    for i in range(num_miners)
]
reward_basis = 150
data = {
    "scores": [],
    "rewards": [],
    "winner": [],
    "alive": [],
    "exit_reasoning": [],
    "revenue": [],
    "duration": [],
} 
incentive_schemes = ["winner_take_all", "top_n", "weighted"]
for rd in range(rounds):
    scores = [
        miner.score_round(
            sentences=df_P1["review"].tolist(),
            y=df_P1["rating"].tolist(),
            prev_winner=-1 if rd == 0 else pre_winner,
        )
        for miner in miners
    ]
    pre_winner = np.argmin(np.array([s if s is not None else 1000 for s in scores]))
    data["winner"].append(int(pre_winner))
    rewards = [
        reward_basis if minerid == pre_winner else 0 for minerid, _ in enumerate(scores)
    ]
    [miner.update_round_data(reward=rewards[m]) for m, miner in enumerate(miners)]
    data["scores"].append(scores)
    data["rewards"].append(rewards)
    data["alive"].append([miner.alive for miner in miners])
    data["exit_reasoning"].append([miner.exit_reasoning for miner in miners])
    data["revenue"].append([miner.get_revenue() for miner in miners])
    d = round((time.time() - durations[-1])/60, 2)
    print(f"round: {rd} winner: {pre_winner} score: {miners[pre_winner].current_score} duration={d}min")
    durations.append(time.time())
    data["duration"].append(d)
    df_results = pd.DataFrame(data)
    df_results.to_excel("./exports/sim_round100_1.xlsx")
print(data)
print("END")

# NOTE: agents will get high order models which takes way longer with numpy single core MLP implementation > move to pytorch or multi processing
