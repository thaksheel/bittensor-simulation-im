import numpy as np
import pandas as pd
import httpx
import json
import time
from typing import Dict, List

from utils import block_collection, BlockSnapshot


class RateLimitedClient:
    def __init__(
        self, sn: int, max_requests: int = 5, cooldown: int = 60, display: bool = False
    ):
        self.max_requests = max_requests
        self.cooldown = cooldown
        self.client: httpx.Client = None
        self.count = 0
        self.display = display
        self.sn = sn

    def __enter__(self):
        # TODO: resolve time out error after long idle time, should be a parameter for timeout set to something high
        self.client = httpx.Client(timeout=100)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.client.close()

    def get(self, *args, **kwargs):
        return self._request("get", *args, **kwargs)

    def post(self, *args, **kwargs):
        return self._request("post", *args, **kwargs)

    def _request(self, method, *args, **kwargs):
        if self.count > 0 and self.count % self.max_requests == 0:
            if self.display:
                print(f"waiting for {self.cooldown}s for sn={self.sn}")
            time.sleep(self.cooldown)
        self.count += 1
        return getattr(self.client, method)(*args, **kwargs)

    def _request_inactive(self, method, *args, **kwargs):
        while True:
            r = getattr(self.client, method)(*args, **kwargs)
            try:
                data = r.json()
            except Exception:
                return r  # Non-JSON response, return normally
            if isinstance(data, dict) and "status_code" in data:
                if self.display:
                    print(f"[sn={self.sn}] Rate limit hit (status_code={data['status_code']}). "
                        f"Cooling down {self.cooldown}s...")
                time.sleep(self.cooldown)
                continue  # retry same request
            return r


class MetagraphFetch:
    def __init__(
        self,
        url: str,
        headers: Dict,
        params: Dict,
        display: bool = True,
        seed: int = 42, 
        page_end: int = None,
    ):
        self.display = display
        self.url = url
        self.headers = headers
        self.params = params
        self.seed = seed 

        self.page_end = page_end
        self.keys = [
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

    def netuid_sampler(
        self,
        n,
        m,
        low1=1,
        high1=65,
        low2=66,
        high2=128,
        shuffle=True,
    ) -> List[int]:
        np.random.seed(self.seed)
        set1 = np.random.choice(np.arange(low1, high1 + 1), size=n, replace=False)
        set2 = np.random.choice(np.arange(low2, high2 + 1), size=m, replace=False)
        out = np.concatenate([set1, set2])
        if shuffle:
            np.random.shuffle(out)
        return out.tolist()

    def convert_numeric_strings(self, d: Dict) -> Dict:
        out = {}
        for k, v in d.items():
            if isinstance(v, str):
                if v.isdigit():
                    out[k] = int(v)
                    continue
                try:
                    out[k] = float(v)
                    continue
                except ValueError:
                    pass
                out[k] = v
            else:
                out[k] = v
        return out

    def parse_metagraph_response(self, sn_data: List[Dict], keys: List[str]):
        blocks = np.unique([d["block_number"] for d in sn_data])
        bsnp_ = dict(zip(keys, [np.zeros(256, dtype=object) for _ in keys]))
        snapshots = []
        for block in blocks:
            block_data = [data for data in sn_data if data["block_number"] == block]
            for bd in block_data:
                bd = self.convert_numeric_strings(bd)
                for key in keys:
                    if bd['uid'] > 255: 
                        continue
                    bsnp_[key][bd["uid"]] = bd[key]
            bsnp = BlockSnapshot(
                netuid=block_data[0]["netuid"],
                block_num=block,
                consensus=bsnp_["consensus"],
                incentive=bsnp_["incentive"],
                dividends=bsnp_["dividends"],
                emission=bsnp_["emission"],
                active=bsnp_["active"],
                validator_permit=bsnp_["validator_permit"],
                stake=bsnp_["stake"],
                alpha_stake=bsnp_["alpha_stake"],
                timestamp=block_data[0]["timestamp"],
                validator_trust=bsnp_["validator_trust"],
                last_update=bsnp_["updated"],
                uids=bsnp_["uid"],
                weights=None,
                hparams=None,
                mechanism_count=None,
                mechanism_id=None,
                bonds=None,
                tao_stake=None,
            )
            snapshots.append(bsnp)
        return np.array(snapshots)

    def fetch(self, client: httpx.Client, url, headers, params):
        r = client.get(url, headers=headers, params=params)
        return r.json()

    def collect(
        self,
        n: int,
        m: int,
        blocks: List[int],
        max_requests: int = 5,
        cooldown: int = 61,
        sns: List[int] = None,
    ):
        snapshots = []
        if sns is None:
            sns = self.netuid_sampler(n=n, m=m)
        page_start = 1 
        i = sns[0]
        with RateLimitedClient(
            sn=i, max_requests=max_requests, cooldown=cooldown
        ) as client:
            for i in sns:
                subnet_data = []
                self.params["netuid"] = i
                if self.display: 
                    f = f"""collecting sn={i} len(blocks)={len(blocks)} est_duration={round(len(blocks)/5 * (cooldown/60) / 60, 3)}hrs"""
                    print(f)
                for block in blocks:
                    # collecting page=1
                    self.params["page"] = page_start
                    self.params["block_start"] = block
                    self.params["block_end"] = block + 7192  # one day of blocks
                    res = self.fetch(client, self.url, self.headers, self.params)
                    subnet_data.append(res["data"])

                    if self.page_end is None:
                        total_pages = res["pagination"]["total_pages"]
                    else:
                        total_pages = self.page_end

                    if total_pages <= 2 and total_pages > 1:
                        self.params["page"] = 2
                        res = self.fetch(client, self.url, self.headers, self.params)
                        subnet_data.append(res["data"])
                    else:
                        for page in range(2, total_pages + 1):
                            self.params["page"] = page
                            res = self.fetch(
                                client, self.url, self.headers, self.params
                            )
                            subnet_data.append(res["data"])
                if self.display:
                    print(
                        f"sn={i} collected with total_pages={total_pages} len(data)={len(subnet_data)}"
                    )
                subnet_data = [s for sn in subnet_data for s in sn]
                # subnet_data = [sn for sn in subnet_data]
                snapshots.append(self.parse_metagraph_response(subnet_data, self.keys))
        snapshots = [s for snap in snapshots for s in snap]
        return snapshots


if __name__ == "__main__":
    url = "https://api.taostats.io/api/metagraph/history/v1"
    headers = {
        "accept": "application/json",
        "Authorization": "tao-d979f491-00c4-423a-9116-3154b10e1796:4fa656f3",
    }
    blocks = block_collection(100, 7917311, duration_month=5)
    params = {
        "block_start": blocks[0],
        "block_end": blocks[-1],
        "limit": 200,  # limit200 controls how many neuron uids to send at once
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
        display=True,
        page_end=None,
    )
    snapshots = mf.collect(n=0, m=1, max_requests=5, cooldown=65)

    # NOTE: test with cached file
    # with open("./exports/data_49sns_948.json", "r") as f:
    #     data = json.load(f)
    # sn116_data = np.array([d for da in data for d in da if d["netuid"] == 116])
    # snapshots = mf.parse_metagraph_response(sn116_data, 116, keys)

    print(snapshots[0].uids[snapshots[0].active == True])
    print("END")
