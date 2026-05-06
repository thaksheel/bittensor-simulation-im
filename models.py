import numpy as np
from sklearn.neural_network import MLPRegressor
import pandas as pd
from typing import List
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
import warnings

from utils import build_tfidf, MLPConfigs

warnings.filterwarnings("ignore")


class BaseSentimentModel:
    def __init__(self, sentences, y):
        self.sentences = sentences
        self.X = build_tfidf(sentences=sentences)
        self.y = y

    def evaluate(self, config: MLPConfigs, test_size):
        model = MLPRegressor(
            hidden_layer_sizes=config.hidden_layer_sizes,
            activation=config.activation,
            solver=config.solver,
            learning_rate_init=config.learning_rate_init,
            batch_size=config.batch_size,
            alpha=config.alpha,
            max_iter=config.max_iter,
            random_state=42,
        )
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=42
        )
        try: 
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            score = root_mean_squared_error(y_true=y_test, y_pred=y_pred)
            return score
        except ValueError: 
            print(f"ValueError with config={config}")
            return None 

    def evaluates(self, test_size: float, configs: List[MLPConfigs]):
        return [
            self.evaluate(config=config, test_size=test_size) for config in configs
        ]


if __name__ == "__main__":
    df = pd.read_csv("./data/sr_P1.csv")
    df = df.sample(n=1000, random_state=42)
    sentences, y = df["review"].to_numpy(), df["rating"].to_numpy()

    configs = [
        # shallow
        MLPConfigs(
            hidden_layer_sizes=(64,),
            activation="relu",
            learning_rate_init=0.001,
            solver="adam",
            max_iter=50,
            alpha=0.00001,
            batch_size=16,
        ),
        # deeper network
        MLPConfigs(
            hidden_layer_sizes=(256, 128),
            activation="tanh",
            learning_rate_init=0.0005,
            solver="adam",
            max_iter=80,
            alpha=0.00001,
            batch_size=16,
        ),
        # very sensitive with SGD
        MLPConfigs(
            hidden_layer_sizes=(512, 256, 128),
            activation="relu",
            learning_rate_init=0.01,
            solver="adam",
            max_iter=100,
            alpha=0.00001,
            batch_size=16,
        ),
        # extremely unstable with small batches
        MLPConfigs(
            hidden_layer_sizes=(128, 128, 128),
            activation="relu",
            learning_rate_init=0.05,
            solver="sgd",
            max_iter=100,
            alpha=0.0001,
            batch_size=16,
        ),
        # wide single layer
        MLPConfigs(
            hidden_layer_sizes=(1024,),
            activation="relu",
            learning_rate_init=0.001,
            solver="adam",
            max_iter=100,
            alpha=0.0001,
            batch_size=60,
        ),
        # suggested from copilot
        MLPConfigs(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            learning_rate_init=0.005,
            solver="adam",
            max_iter=100,
            alpha=0.0005,
            batch_size=150,
        ),
        # suggested from copilot 2
        MLPConfigs(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            learning_rate_init=0.001,
            solver="adam",
            max_iter=200,
            alpha=0.0005,
            batch_size=64,
        ),
        # suggested from copilot 3
        MLPConfigs(
            hidden_layer_sizes=(256, 128, 64),
            activation="tanh",
            learning_rate_init=0.0005,
            solver="adam",
            max_iter=250,
            alpha=0.0001,
            batch_size=64,
        ),
        # suggested from copilot 4
        MLPConfigs(
            hidden_layer_sizes=(512, 256, 128),
            activation="tanh",
            learning_rate_init=0.0008,
            solver="adam",
            max_iter=300,
            alpha=0.0005,
            batch_size=64,
        ),
    ]

    bsm = BaseSentimentModel(sentences=sentences, y=y, configs=configs)
    scores = bsm.evaluates(test_size=0.2)
    df_scores = pd.DataFrame(
        {
            "miner": ["self" if i < 5 else "copilot" for i in range(len(configs))],
            "scores": scores,
        }
    )
    print(df_scores)
