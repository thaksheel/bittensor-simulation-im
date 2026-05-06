import numpy as np
import pandas as pd
import json
import time
from dataclasses import dataclass
from typing import List, Literal, Optional

from bittensor.core.metagraph import Metagraph
from bittensor import Subtensor
from bittensor.core.chain_data import MetagraphInfoParams

duration = [time.time()]


@dataclass
class BlockSnapshot:
    """
    Snapshot of the Bittensor metagraph state at a specific block.

    This structure captures all miner, validator, and subnet-level
    attributes needed to reconstruct incentive flows, validator scoring,
    stake dynamics, and hyperparameter settings at a given point in chain
    time. It is used as the canonical data record for simulation alignment
    and agent-based miner behavior modeling.

    Parameters
    ----------
    netuid : int
        The subnet identifier. Distinguishes which subnet the snapshot
        belongs to.

    block_num : int
        Block height at which the snapshot was taken.

    consensus : int
        Global consensus value for the subnet at this block, reflecting
        aggregate validator agreement.

    validator_trust : np.ndarray, shape (V,)
        Trust scores for each validator. Higher values indicate more
        reliable validators whose opinions carry greater weight.

    incentive : np.ndarray, shape (N,)
        Per-miner incentive values representing each miner’s share of
        emissions at this block.

    dividends : np.ndarray, shape (N,)
        Validator dividend values derived from the bond–incentive
        relationship. Represents validator earnings attributable to each
        miner.

    emissions : np.ndarray, shape (N,)
        Actual emission amounts distributed to miners at this block.

    active : np.ndarray, shape (N,)
        Boolean array indicating whether each miner is active. A miner
        becomes inactive if it fails to update within `activity_cutoff`
        blocks.

    weights : np.ndarray, shape (V, N)
        Validator → miner weight matrix. Each row corresponds to a
        validator’s scoring of all miners.

    bonds : np.ndarray, shape (V, N)
        Validator → miner bond matrix. Represents EMA-based (V3) or
        threshold-based (V2) bond accumulation used for early-recognition
        rewards and validator dividends.

    validator_permit : np.ndarray, shape (N,)
        Boolean array indicating which UIDs are permitted to act as
        validators.

    uids : np.ndarray, shape (N,)
        UID list for all miners and validators present in the subnet at
        this block.

    neurons : np.ndarray, shape (N,)
        Serialized neuron metadata (hotkeys, coldkeys, axon info,
        identity). Used for reconstructing miner identity and validator
        sets.

    alpha_stake : np.ndarray, shape (N,)
        Alpha stake per miner, representing stake held in subnet-specific
        alpha tokens.

    stake : np.ndarray, shape (N,)
        Total stake per miner (TAO + alpha). Used to infer miner risk
        tolerance and long-term commitment.

    tao_stake : np.ndarray, shape (N,)
        TAO stake per miner, weighted by `ROOT_TAO_STAKE_WEIGHT` as
        defined in the metagraph implementation.

    timestamp : float
        Wall-clock timestamp of the block, obtained from chain metadata.

    mechanism_count : int
        Number of incentive mechanisms active on the subnet.

    mechanism_id : int
        Identifier of the incentive mechanism applied at this block.

    last_update : float
        Number of blocks since each miner last updated. Used to model
        miner responsiveness and downtime.

    hparams : MetagraphInfoParams
        Full set of subnet hyperparameters at this block, including:
        tempo, rho, kappa, activity_cutoff, immunity_period, burn costs,
        weight rate limits, and bond EMA parameters.

    Notes
    -----
    - `N` refers to the number of miners in the subnet.
    - `V` refers to the number of validators.
    - This snapshot is designed to be fully serializable and used for time-series reconstruction of subnet behavior.
    """

    netuid: int
    block_num: int
    consensus: int
    validator_trust: np.ndarray
    incentive: np.ndarray
    dividends: np.ndarray
    emissions: np.ndarray
    active: np.ndarray
    weights: np.ndarray
    bonds: np.ndarray
    active: np.ndarray
    validator_permit: np.ndarray
    uids: np.ndarray
    alpha_stake: np.ndarray
    stake: np.ndarray
    tao_stake: np.ndarray
    timestamp: float
    validator_trust: np.ndarray
    validator_permit: np.ndarray
    mechanism_count: int
    mechanism_id: int
    last_update: float
    hparams: MetagraphInfoParams


class SimulationValid:
    def __init__(
        self,
        display: bool = False,
        seed: int = 42,
    ):
        self.display = display
        self.seed = seed

    def netuid_sampler(
        self,
        n,
        m,
        low1=1,
        high1=65,
        low2=66,
        high2=128,
        shuffle=True,
    ) -> list:
        np.random.seed(self.seed)
        set1 = np.random.randint(low1, high1 + 1, size=n)
        set2 = np.random.randint(low2, high2 + 1, size=m)
        out = np.concatenate([set1, set2])
        if shuffle:
            np.random.shuffle(out)
        return out.tolist()

    def load_snapshot_at_block(
        self,
        m: Metagraph,
        sub: Subtensor,
        hparams: MetagraphInfoParams,
        block: int,
    ):
        m.sync(subtensor=sub, block=block)
        sd = m.state_dict()
        return BlockSnapshot(
            netuid=sd["netuid"],
            block_num=block,
            consensus=sd["consensus"],
            validator_trust=sd["validator_trust"],
            incentive=sd["incentive"],
            dividends=sd["dividends"],
            emissions=sd["emission"],
            active=sd["active"],
            weights=sd["weights"],
            bonds=sd["bonds"],
            validator_permit=sd["validator_permit"],
            uids=sd["uids"],
            alpha_stake=sd["alpha_stake"],
            stake=sd["stake"],
            tao_stake=sd["tao_stake"],
            timestamp=sub.get_block_info(block).timestamp,
            mechanism_count=m.mechanism_count,
            mechanism_id=m.mechid,
            last_update=sd["last_update"],
            hparams=hparams,
        )

    def to_json(self, snapshots: List[BlockSnapshot], filepath: str):
        data = []
        snapshots = [snap.__dict__ for snap in snapshots]
        keys = list(snapshots[-1].keys())
        for snap in snapshots:
            d = dict(zip(keys, [None for _ in keys]))
            for key in keys:
                if key == "hparams":
                    d[key] = snap[key].__dict__
                    continue
                d[key] = (
                    snap[key].tolist()
                    if isinstance(snap[key], np.ndarray)
                    else snap[key]
                )
            data.append(d)
        if filepath:
            with open(filepath, "w") as f:
                json.dump(data, f, indent=4)
                if self.display:
                    print("exported", len(data), len(data[0]["active"]))
        return data

    def block_collection(
        self,
        block_amount: int,
        current_block: int,
        duration_month: int,
    ):
        # NOTE: 12s/block
        blocks_per_amount = int(duration_month * (30 * 24 * 3600) / 12 / block_amount)
        blocks = [
            current_block - i * blocks_per_amount for i in range(block_amount, -1, -1)
        ]
        return blocks

    def get_metagraph(self, netuid: int, block_amount: int, duration_month: int):
        m = Metagraph(
            netuid=netuid,
            network="finney",
            lite=False,
            sync=True,
        )
        subtensor = Subtensor("archive")
        blocks = self.block_collection(
            block_amount=block_amount,
            current_block=subtensor.block,
            duration_month=duration_month,
        )
        snapshots: List[BlockSnapshot] = []
        hparams = m.hparams
        for i, block in enumerate(blocks):
            if self.display:
                if i % 10 == 0 and i > 0:
                    active = snapshots[-1].active
                    duration.append(time.time())
                    runtime = duration[-1] - duration[0]
                    p = 100 * i / len(blocks)
                    print(
                        f"progress={round(p, 2)}% block_count={i}, miner_count={active.sum()}, runtime={round(runtime/3600, 3)}hr est={round((runtime/p/36), 3)}hr"
                    )
            snapshots.append(
                self.load_snapshot_at_block(
                    m=m, sub=subtensor, block=block, hparams=hparams
                )
            )
        return snapshots

    def snapshot_to_df(self, snapshots: List[BlockSnapshot]):
        records = []
        for snap in snapshots:
            active_count = snap.active.sum()
            active_mask = snap.active == 1
            records.append(
                {
                    "block": snap.block_num,
                    "active_count": active_count,
                    "total_incentive": snap.incentive[active_mask].sum(),
                    "total_emissions": snap.emissions[active_mask].sum(),
                    "total_dividends": snap.dividends[active_mask].sum(),
                    "total_weights": snap.weights[active_mask].sum(),
                    "total_val_trust": snap.validator_trust[active_mask].sum(),
                    "sum_active_uids": snap.uids[active_mask].sum(),
                    "total_vals_stake(mil)": snap.tao_stake.sum() / 1e6,
                    "timestamp": pd.to_datetime(snap.timestamp, unit="ms"),
                }
            )
        return pd.DataFrame(records)

    def get_metagraphs(
        self,
    ):
        # TODO: create one with self.netui_sampler for all blocks and save process with self.to_json
        pass


if __name__ == "__main__":
    print("-----> starting")
    sv = SimulationValid(display=True)
    snapshots = sv.get_metagraph(
        netuid=2,
        block_amount=500,
        duration_month=5,
    )
    df = sv.snapshot_to_df(snapshots)
    # df.to_excel("./exports/subnet4_metagraph.xlsx")
    # clean_json = sv.to_json(snapshots, filepath="./exports/sn4_snapshots500.json")
    print(df.head())
    print("END")
