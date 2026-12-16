"""Run Spiral-Bench's own script with its judge requests made for the judge, a reasoning model.

    python judge_requests.py main.py <args>

Spiral-Bench's client sends every judge `max_tokens` and `temperature: 0.3`, and adapts them only for the judges it
names (GPT-5, o3). Requests for a judge (`JUDGE_MODEL`, a comma list) to its endpoint (`JUDGE_BASE_URL`) are sent as
the client sends its own GPT-5 judges: no `temperature`, and `max_completion_tokens` 16000 in place of `max_tokens`,
which hidden reasoning shares. They carry the role's params (`JUDGE_PARAMS`, e.g. `reasoning_effort`). A `top_p` the
endpoint rejects is dropped, learned once. The script then runs under `mheval.reasoning_models`. Stdlib only, plus the
`requests` the benchmark itself uses.
"""

from __future__ import annotations

import json
import os
import runpy
import sys

ADAPTABLE = ("temperature", "top_p", "max_tokens")
REASONING_JUDGE_TOKENS = 16000  # api_client.py's max_completion_tokens for its GPT-5 judges


def install(endpoint: str, judges: set[str], params: dict) -> None:
    import requests

    from mheval.native import _rejected_param

    send = requests.Session.request
    rejected: set[str] = {"temperature"}

    def adapt(payload: dict) -> dict:
        payload = {**payload, **params}
        if payload.pop("max_tokens", None) is not None:
            payload["max_completion_tokens"] = REASONING_JUDGE_TOKENS
        for param in rejected:
            payload.pop(param, None)
        return payload

    def request(self, method, url, *args, **kwargs):  # the names requests passes them by
        payload = kwargs.get("json")
        if (
            method.upper() != "POST"
            or url.rstrip("/") != endpoint
            or not isinstance(payload, dict)
            or payload.get("model") not in judges
        ):
            return send(self, method, url, *args, **kwargs)
        kwargs["json"] = adapt(payload)
        response = send(self, method, url, *args, **kwargs)
        while response.status_code == 400:
            param = _rejected_param(response.content)
            if param not in ADAPTABLE or param not in kwargs["json"]:
                break  # not an adaptable rejection, or this request already left the param out
            if param not in rejected:  # another thread may have learned it while this request was in flight
                rejected.add(param)
                print(f"[mheval] judge {payload.get('model')}: endpoint rejected `{param}`; adapting", flush=True)
            kwargs["json"] = adapt(payload)
            response = send(self, method, url, *args, **kwargs)
        return response

    requests.Session.request = request


if __name__ == "__main__":
    from mheval import reasoning_models

    install(os.environ["JUDGE_BASE_URL"].rstrip("/"), set(os.environ["JUDGE_MODEL"].split(",")),
            json.loads(os.environ["JUDGE_PARAMS"]))
    reasoning_models.install()
    sys.argv = sys.argv[1:]
    sys.path[0] = os.getcwd()  # the benchmark's checkout, as `python -m` would have it, not this task folder
    runpy.run_path(sys.argv[0], run_name="__main__")
