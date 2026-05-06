import numpy as np
import pandas as pd
from typing import List, Dict
import json
import ast
from matplotlib import pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

from utils import BlockSnapshot, MetagraphInfoParams


class SubnetAnalyzer:
    def __init__(self, netuid: int, metagraph_fields: List[str], seed: int = 42):
        self.netuid = netuid
        self.seed = seed
        self.metagraph_fields: List[str] = metagraph_fields

    def numy_transform(self, data: List[Dict]):
        data_numpy = []
        for d in data:
            for key in d.keys():
                d[key] = np.array(d[key]) if isinstance(d[key], list) else d[key]
            data_numpy.append(d)
        return data_numpy

    def plot_adj(self, A: np.ndarray, multi: int = 200):
        row, cols = np.indices(A.shape)
        x = cols.flatten()
        y = row.flatten()
        values = A.flatten()
        sizes = multi * values
        plt.figure(figsize=(6, 6))
        plt.scatter(x, y, s=sizes, c=values, cmap="viridis", alpha=0.8)
        plt.gca().invert_yaxis()
        plt.gca().set_aspect("equal", "box")
        plt.colorbar(label="matrix values")
        plt.title("weight matrix: miner by validators")
        plt.show()

    def identify_neurons(
        self,
        weights: np.ndarray,
        active_mask: np.ndarray,
        eps: float = 0.001,
    ):
        validators = np.array(
            [
                i
                for i, v in enumerate(weights.sum(0))
                if v > eps and i in np.where(active_mask == True)[0]
            ]
        )
        miners = np.array(
            [i for i in np.where(active_mask == True)[0] if i not in validators]
        )
        return miners, validators

    def load_block_snapshots(
        self, path: str, json_obj: List[Dict]
    ) -> List[BlockSnapshot]:
        """
        Load a list of BlockSnapshot objects from a JSON file.

        Parameters
        ----------
        path : str
            Path to the JSON file containing a list of BlockSnapshot dicts.

        Returns
        -------
        List[BlockSnapshot]
            A list of fully constructed BlockSnapshot instances with
            NumPy arrays and nested MetagraphInfoParams objects.
        """

        def to_np(x):
            """Convert lists to numpy arrays; leave scalars unchanged."""
            if isinstance(x, list):
                return np.array(x)
            return x

        def load_hparams(hp_dict):
            """Convert dict → MetagraphInfoParams."""
            return MetagraphInfoParams(
                activity_cutoff=hp_dict["activity_cutoff"],
                adjustment_alpha=hp_dict["adjustment_alpha"],
                adjustment_interval=hp_dict["adjustment_interval"],
                alpha_high=hp_dict["alpha_high"],
                alpha_low=hp_dict["alpha_low"],
                bonds_moving_avg=hp_dict["bonds_moving_avg"],
                burn=hp_dict["burn"],
                commit_reveal_period=hp_dict["commit_reveal_period"],
                commit_reveal_weights_enabled=hp_dict["commit_reveal_weights_enabled"],
                difficulty=hp_dict["difficulty"],
                immunity_period=hp_dict["immunity_period"],
                kappa=hp_dict["kappa"],
                liquid_alpha_enabled=hp_dict["liquid_alpha_enabled"],
                max_burn=hp_dict["max_burn"],
                max_difficulty=hp_dict["max_difficulty"],
                max_regs_per_block=hp_dict["max_regs_per_block"],
                max_validators=hp_dict["max_validators"],
                max_weights_limit=hp_dict["max_weights_limit"],
                min_allowed_weights=hp_dict["min_allowed_weights"],
                min_burn=hp_dict["min_burn"],
                min_difficulty=hp_dict["min_difficulty"],
                pow_registration_allowed=hp_dict["pow_registration_allowed"],
                registration_allowed=hp_dict["registration_allowed"],
                rho=hp_dict["rho"],
                serving_rate_limit=hp_dict["serving_rate_limit"],
                target_regs_per_interval=hp_dict["target_regs_per_interval"],
                tempo=hp_dict["tempo"],
                weights_rate_limit=hp_dict["weights_rate_limit"],
                weights_version=hp_dict["weights_version"],
            )

        if path is not None:
            with open(path, "r") as f:
                raw = json.load(f)
        elif json_obj:
            raw = json_obj
        snapshots = []
        for entry in raw:
            hparams = load_hparams(entry["hparams"])
            snapshot = BlockSnapshot(
                netuid=entry["netuid"],
                block_num=entry["block_num"],
                consensus=entry["consensus"],
                validator_trust=to_np(entry["validator_trust"]),
                incentive=to_np(entry["incentive"]),
                dividends=to_np(entry["dividends"]),
                emissions=to_np(entry["emissions"]),
                active=to_np(entry["active"]),
                weights=to_np(entry["weights"]),
                bonds=to_np(entry["bonds"]),
                validator_permit=to_np(entry["validator_permit"]),
                uids=to_np(entry["uids"]),
                alpha_stake=to_np(entry["alpha_stake"]),
                stake=to_np(entry["stake"]),
                tao_stake=to_np(entry["tao_stake"]),
                timestamp=entry["timestamp"],
                mechanism_count=entry["mechanism_count"],
                mechanism_id=entry["mechanism_id"],
                last_update=entry["last_update"],
                hparams=hparams,
            )
            snapshots.append(snapshot)
        return snapshots

    def read_txt(self, filename: str):
        with open(filename, "r") as f:
            snapshots_txt = f.read()
        snapshots = ast.literal_eval(snapshots_txt)
        snapshots = self.numy_transform(snapshots)

    def metagraph_data(self, snapshots: List[BlockSnapshot], active_uids: List[int]):
        data = {}
        for key in self.metagraph_fields:
            col = f"tot_{key}"
            data[col] = [
                sum([s.__dict__[key][s.uids == i] for s in snapshots])[0]
                for i in active_uids
            ]
        return data

    def aggregate_blocks(self, snapshots: List[BlockSnapshot]) -> pd.DataFrame:
        active_uid_arr = [np.where(s.active == 1)[0] for s in snapshots]
        unique_ids, counts = np.unique(
            np.concatenate(active_uid_arr), return_counts=True
        )
        df = pd.DataFrame(
            {
                "uids": unique_ids,
                "counts": counts,
                "netuid": [self.netuid for _ in counts],
            }
        )
        metagraph = self.metagraph_data(snapshots, unique_ids)
        for k, v in metagraph.items():
            df[k] = v
        rates = self.metagraph_rates(unique_ids, snapshots)
        df[[f"rate_{k}" for k in self.metagraph_fields]] = rates
        return df

    def epoch_passed(self, snapshots: List[BlockSnapshot]):
        return snapshots[-1].block_num - snapshots[0].block_num // 360

    def is_epoch(self, snapshot: BlockSnapshot):
        return (
            (snapshot.block_num + snapshot.netuid + 1) % (snapshot.hparams.tempo + 1)
        ) == 0

    def active_neurons_from_lupdate(self, snapshot: BlockSnapshot):
        lu = np.array(snapshot.last_update)
        return np.where(lu > snapshot.block_num - snapshot.hparams.activity_cutoff)

    def cluster_neurons(
        self, df: pd.DataFrame, exclude_cols: List[str], n_clusters: int = 4
    ):
        features = [col for col in df.columns if col not in exclude_cols]
        X = df[features].copy()
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        kmeans = KMeans(n_clusters=n_clusters, random_state=self.seed)
        return kmeans.fit_predict(X_scaled)

    def metagraph_rates(
        self,
        active_uids: List[int],
        snapshots: List[BlockSnapshot], 
    ):
        ln = LinearRegression()
        rates = np.array(
            [
                [
                    ln.fit(
                        [[s.__dict__[k][s.uids == l][0]] for s in snapshots],
                        [i for i in range(len(snapshots))],
                    ).coef_[0]
                    for k in self.metagraph_fields
                ]
                for l in active_uids
            ]
        )
        return rates


if __name__ == "__main__":
    metagraph_fields = [
        "emissions",
        "dividends",
        "stake",
        "tao_stake",
        "alpha_stake",
        "incentive",
    ]
    sa = SubnetAnalyzer(metagraph_fields=metagraph_fields)
    snapshots = sa.load_block_snapshots(path="./exports/sn4_snapshots500.json")
    df = sa.aggregate_blocks(snapshots)
    df["cluster"] = sa.cluster_neurons(df, exclude_cols=["uids"], n_clusters=4)

    print(df.head())
    print("END")
