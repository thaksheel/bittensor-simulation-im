import pandas as pd
import numpy as np
import time

from simulation_valid_taostats import MetagraphFetch
from subnet_analyzer import SubnetAnalyzer
from utils import block_collection


duration = [time.time()]
url = "https://api.taostats.io/api/metagraph/history/v1"
headers = {
    "accept": "application/json",
    "Authorization": "tao-d979f491-00c4-423a-9116-3154b10e1796:4fa656f3",
}
blocks = block_collection(12, 7917311, duration_month=5)
params = {
    "block_start": blocks[0],
    "block_end": blocks[-1],
    "limit": 256,  # limit controls how many neuron uids to send at once
    "order": "block_number_desc",
    "netuid": None,
    "page": None,
}
keys = [
    "consensus",
    "incentive",
    "dividends",
    "emission",
    "active",
    "validator_permit",
    "block_number",
    "stake",
    "alpha_stake",
    "validator_trust",
    "updated",
    "uid",
]
mf = MetagraphFetch(
    params=params,
    headers=headers,
    url=url,
    display=False,
    page_end=None,
)
sns = mf.netuid_sampler(n=3, m=3)
dfs = []
for s, sn in enumerate(sns):
    snapshots = mf.collect(
        blocks=blocks, sns=[sn], n=None, m=None, max_requests=5, cooldown=65
    )
    metagraph_fields = [
        "emission",
        "dividends",
        "stake",
        "alpha_stake",
        "incentive",
    ]
    netuids = np.unique(np.array([s.netuid for s in snapshots]))
    for netuid in netuids:
        sa = SubnetAnalyzer(netuid=netuid, metagraph_fields=metagraph_fields)
        df = sa.aggregate_blocks([s for s in snapshots if s.netuid == netuid])
        dfs.append(df)
    df_all = pd.concat(dfs, axis=0)
    df_all["cluster"] = sa.cluster_neurons(
        df_all, exclude_cols=["uids", "netuid", "cluster"], n_clusters=4
    )
    df_all.to_excel("./exports/subnets_metagraph7.xlsx", index=False)
    est_duration = round((time.time() - duration[-1]) * (len(sns) / (s + 1)) / 3600, 3)
    print(
        f"netuid={sn} complete, progress={round(s/len(sns)*100, 2)}% est_duration={est_duration}hrs"
    )
    duration.append(time.time())
    time.sleep(60)


print("===> END")
