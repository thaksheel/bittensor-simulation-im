import pandas as pd
import numpy as np

from simulation_valid import SimulationValid
from subnet_analyzer import SubnetAnalyzer


def netuid_sampler(
    n, m, low1=1, high1=65, low2=66, high2=128, shuffle=True, seed: int = 42
) -> list:
    np.random.seed(seed)
    set1 = np.random.randint(low1, high1 + 1, size=n)
    set2 = np.random.randint(low2, high2 + 1, size=m)
    out = np.concatenate([set1, set2])
    if shuffle:
        np.random.shuffle(out)
    return out.tolist()


sv = SimulationValid(display=True)
netuids = netuid_sampler(n=0, m=1)
dfs = []
for netuid in netuids:
    snapshots = sv.get_metagraph(netuid=netuid, block_amount=5, duration_month=5)
    metagraph_fields = [
        "emissions",
        "dividends",
        "stake",
        "tao_stake",
        "alpha_stake",
        "incentive",
    ]
    sa = SubnetAnalyzer(netuid=netuid, metagraph_fields=metagraph_fields)
    df = sa.aggregate_blocks(snapshots)
    df["cluster"] = sa.cluster_neurons(df, exclude_cols=["uids"], n_clusters=4)
    dfs.append(df)

df_all = pd.concat(dfs, axis=0, ignore_index=False)
# df_all.to_excel("./exports/subnets_metagraph.xlsx")

print("===> END")