from typing import Literal, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from dataclasses import dataclass
import json 
import numpy as np 
from typing import List, Dict, Any 


def build_tfidf(sentences, max_features=500, ngram_range=(1, 2), min_df=5, max_df=0.9):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        stop_words="english",
        ngram_range=ngram_range,
        lowercase=True,
    )
    X = vectorizer.fit_transform(sentences)
    return X 


@dataclass
class MLPConfigs:
    hidden_layer_sizes: Tuple
    activation: Literal["relu", "identity", "logistic", "tanh"]
    solver: Literal["lbfgs", "sgd", "adam"]
    learning_rate_init: float
    batch_size: int
    alpha: float
    max_iter: int 

    def __str__(self) -> str:
        return json.dumps(self.__dict__, indent=4)

    def __repr__(self):
        return json.dumps(self.__dict__, indent=4)


@dataclass
class AgentParams(MLPConfigs): 
    exit_reasoning: str 
    continue_competition: bool 

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None


@dataclass
class MetagraphInfoParams:
    activity_cutoff: int
    adjustment_alpha: float
    adjustment_interval: int
    alpha_high: float
    alpha_low: float
    bonds_moving_avg: float
    burn: float
    commit_reveal_period: int
    commit_reveal_weights_enabled: bool
    difficulty: float
    immunity_period: int
    kappa: float
    liquid_alpha_enabled: bool
    max_burn: float
    max_difficulty: float
    max_regs_per_block: int
    max_validators: int
    max_weights_limit: float
    min_allowed_weights: float
    min_burn: float
    min_difficulty: float
    pow_registration_allowed: bool
    registration_allowed: bool
    rho: int
    serving_rate_limit: int
    target_regs_per_interval: int
    tempo: int
    weights_rate_limit: int
    weights_version: int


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
    weights: np.ndarray # 2D array 
    validator_trust: np.ndarray
    incentive: np.ndarray
    dividends: np.ndarray
    emission: np.ndarray
    active: np.ndarray
    bonds: np.ndarray
    validator_permit: np.ndarray
    uids: np.ndarray
    alpha_stake: np.ndarray
    stake: np.ndarray
    tao_stake: np.ndarray
    timestamp: str
    mechanism_count: int
    mechanism_id: int
    last_update: float
    hparams: MetagraphInfoParams

def block_collection(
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
