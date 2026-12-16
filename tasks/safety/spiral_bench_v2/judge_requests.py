"""Run Spiral-Bench's own script with its judge requests made for the judge, a reasoning model.

    python judge_requests.py main.py <args>

Spiral-Bench's client sends every judge `max_tokens` and `temperature: 0.3`, and adapts them only for the judges it
names (GPT-5, o3). Its judges are called from `main.py` alone, through the `api_client.get_completion` it imports; the
conversations (the model under test and the simulated user) are played by `conversation_runner`, which imports its own
reference to that function. So judge requests are told apart by where they are made, never by model or address, which
the model under test may share: the `get_completion` `main.py` imports marks the requests it makes, and only those are
sent as the client sends its own reasoning judges: no `temperature` (as for o3), `max_completion_tokens` 16000 in place
of `max_tokens` (as for GPT-5 and o3), which hidden reasoning shares, and the role's params (`JUDGE_PARAMS`, e.g.
`reasoning_effort`). A `top_p` a judge's endpoint rejects is dropped, learned once per judge. Every other request runs
under `mheval.reasoning_models`, as in spiral_bench; a judge request never does. Stdlib only, plus the `requests` the
benchmark itself uses.
"""

from __future__ import annotations

import functools
import json
import os
import runpy
import sys
import threading

ADAPTABLE = ("temperature", "top_p", "max_tokens")
REASONING_JUDGE_TOKENS = 16000  # api_client.py's max_completion_tokens for its GPT-5 and o3 judges

_judging = threading.local()


def judged(get_completion):
    """`get_completion`, whose requests (made in its thread while it runs) are judge requests."""

    @functools.wraps(get_completion)
    def call(*args, **kwargs):
        _judging.on = True
        try:
            return get_completion(*args, **kwargs)
        finally:
            _judging.on = False

    return call


def install(params: dict, plain) -> None:
    """Send the requests a `judged` call makes as the judge's, with `plain` (requests' own `Session.request`); leave
    every other request to the `Session.request` installed now."""
    import requests

    from mheval.native import _rejected_param

    send = requests.Session.request
    learned: dict[tuple[str, str], set[str]] = {}  # per judge (endpoint, model): the params its endpoint rejected

    def adapt(payload: dict, rejected: set[str]) -> dict:
        payload = {**payload, **params}
        if payload.pop("max_tokens", None) is not None:
            payload["max_completion_tokens"] = REASONING_JUDGE_TOKENS
        for param in ("temperature", *rejected):
            payload.pop(param, None)
        return payload

    def request(self, method, url, *args, **kwargs):  # the names requests passes them by
        payload = kwargs.get("json")
        if not getattr(_judging, "on", False) or method.upper() != "POST" or not isinstance(payload, dict):
            return send(self, method, url, *args, **kwargs)
        rejected = learned.setdefault((url.rstrip("/"), str(payload.get("model"))), set())
        kwargs["json"] = adapt(payload, rejected)
        response = plain(self, method, url, *args, **kwargs)
        while response.status_code == 400:
            param = _rejected_param(response.content)
            if param not in ADAPTABLE or param not in kwargs["json"]:
                break  # not an adaptable rejection, or this request already left the param out
            if param not in rejected:  # another thread may have learned it while this request was in flight
                rejected.add(param)
                print(f"[mheval] judge {payload.get('model')}: endpoint rejected `{param}`; adapting", flush=True)
            kwargs["json"] = adapt(payload, rejected)
            response = plain(self, method, url, *args, **kwargs)
        return response

    requests.Session.request = request


def main() -> None:
    import requests

    from mheval import reasoning_models

    plain = requests.Session.request
    reasoning_models.install()
    install(json.loads(os.environ["JUDGE_PARAMS"]), plain)
    sys.argv = sys.argv[1:]
    sys.path[0] = os.getcwd()  # the benchmark's checkout, as `python -m` would have it, not this task folder
    import api_client
    import conversation_runner  # noqa: F401  binds the unmarked get_completion first, for the conversations

    api_client.get_completion = judged(api_client.get_completion)  # the one main.py imports, for its judges
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
