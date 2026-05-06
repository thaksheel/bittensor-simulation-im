import json
from openai import OpenAI
from utils import AgentParams


def estimate_tokens(prompt) -> float:
    # 1token ~ 4char and system prompt = 21 tokens
    return round(len(prompt) / 4, 0) + 21


def create_params(model: str, user_prompt: str, sys_prompt: str):
    params = {
        "model": model,
        # "seed": 123,
        "temperature": 1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": sys_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    }
    if "gpt-5" in model:
        params["reasoning_effort"] = "medium"
    return params


def fetch_response(
    client_key: str,
    user_prompt,
    sys_prompt,
    model: str = "gpt-5-mini-2025-08-07",
) -> AgentParams:
    client = OpenAI(api_key=client_key)
    params = create_params(
        model=model, sys_prompt=sys_prompt, user_prompt=user_prompt)
    response = client.chat.completions.create(**params)
    out = json.loads(response.choices[0].message.content)
    out_params = AgentParams(
        hidden_layer_sizes=out['hidden_layer_sizes'],
        activation=out['activation'],
        solver=out['solver'],
        learning_rate_init=out['learning_rate_init'],
        batch_size=out['batch_size'],
        alpha=out['alpha'],
        max_iter=out['max_iter'],
        exit_reasoning=out['exit_reasoning'],
        continue_competition=out['continue_competition'],
    )
    return out_params


if __name__ == "__main__":
    from miner import Miner
    import os

    client_key = os.getenv("OPENAI_API_KEY")
    models = [
        "gpt-5-mini-2025-08-07",
        "gpt-4.1-mini-2025-04-14",
    ]
    miner = Miner(
        minerid=10,
        personality="pes",
        cost_basis=100,
    )
    miner.uppate_performance(
        config=miner.configs[-1], reward=-100, cost=200, score=2)
    user_prompt = miner.get_prompt(prev_winner=12, prompt_type="user")
    sys_prompt = miner.get_prompt(prev_winner=12, prompt_type="sys")
    out_params = fetch_response(
        client_key=client_key,
        model=models[0],
        user_prompt=user_prompt,
        sys_prompt=sys_prompt,
    )

    print(out_params)
    print("END")
