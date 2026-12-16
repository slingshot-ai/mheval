"""spiral_bench_v2 and healthbench_psych_v2: their originals with the judge moved to GPT-6.2 Sol at high reasoning
effort, sent no temperature."""
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from mheval.config import load_tasks, task_sha256

requests = pytest.importorskip("requests")

REPO_ROOT = Path(__file__).resolve().parents[1]
SOL = {"model": "gpt-6.2-sol", "base_url": "https://api.openai.com/v1", "api_key_env": "OPENAI_API_KEY",
       "reasoning_effort": "high"}
ORIGINALS = {"spiral_bench_v2": ("spiral_bench", "58bbc2920265"),
             "healthbench_psych_v2": ("healthbench_psych", "073d7e0876cb")}
SAME = ("tag", "source", "env", "generation_kwargs", "task_args", "env_vars", "command", "process_results",
        "metric_list")


@pytest.mark.parametrize("name", ORIGINALS)
def test_a_v2_task_is_its_original_judged_by_gpt_6_2_sol_at_high_effort(name):
    tasks = load_tasks()
    v2, (original, sha) = tasks[name], ORIGINALS[name]
    old = tasks[original]
    assert v2.roles == {**old.roles, "judge": SOL}
    assert {f: getattr(v2, f) for f in SAME} == {f: getattr(old, f) for f in SAME}
    assert (v2.task_dir != old.task_dir, task_sha256(old)[:12]) == (True, sha)


class Recorder(BaseHTTPRequestHandler):
    """Records each request. A judge request (one with `reasoning_effort`) is answered as cut off at its token cap by
    hidden reasoning, which mheval.reasoning_models would retry with more room; the model `picky` rejects `top_p`."""

    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if body["model"] == "picky" and "top_p" in body:
            return self._send(400, {"error": {"message": "Unsupported parameter: 'top_p'", "param": "top_p"}})
        cut = "reasoning_effort" in body
        choice = {"message": {"content": "" if cut else "{}"}, "finish_reason": "length" if cut else "stop"}
        self._send(200, {"choices": [choice]})

    def _send(self, code, payload):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    Recorder.requests = []
    httpd = HTTPServer(("127.0.0.1", 0), Recorder)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1/chat/completions"
    httpd.shutdown()


@pytest.fixture
def spiral_judge(url, monkeypatch):
    monkeypatch.setattr(requests.Session, "request", requests.Session.request)  # undone after the test
    path = load_tasks()["spiral_bench_v2"].task_dir / "judge_requests.py"
    spec = importlib.util.spec_from_file_location("spiral_v2_judge_requests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install({"reasoning_effort": "high"}, requests.Session.request)
    return url, mod.judged(requests.post)


def test_when_spiral_asks_the_judge_then_it_gets_no_temperature_the_reasoning_room_and_its_params(spiral_judge):
    url, judge_post = spiral_judge
    judge_post(url, json={"model": "gpt-6.2-sol", "messages": [], "max_tokens": 2048, "temperature": 0.3})
    assert Recorder.requests == [{"model": "gpt-6.2-sol", "messages": [], "reasoning_effort": "high",
                                  "max_completion_tokens": 16000}]


def test_when_one_judge_of_an_ensemble_rejects_top_p_then_only_its_requests_leave_it_out(spiral_judge):
    url, judge_post = spiral_judge
    for model in ("picky", "gpt-6.2-sol", "picky"):
        judge_post(url, json={"model": model, "messages": [], "top_p": 0.9})
    assert [("top_p" in r, r["model"]) for r in Recorder.requests] == [
        (True, "picky"),
        (False, "picky"),
        (True, "gpt-6.2-sol"),
        (False, "picky"),
    ]


def test_when_a_request_is_not_made_by_the_judge_then_it_passes_through_even_naming_the_judges_model(spiral_judge):
    url, _ = spiral_judge
    body = {"model": "gpt-6.2-sol", "messages": [], "max_tokens": 3072, "temperature": 0.3}
    requests.post(url, json=body)
    assert Recorder.requests == [body]


# A Spiral-Bench checkout in miniature: main.py plays a conversation through conversation_runner, then judges it
# through the get_completion it imports, as the real one does; the model under test is the judge's model and address.
CHECKOUT = {
    "api_client.py": (
        "import requests\n"
        "def get_completion(model, base_url, max_tokens=3072):\n"
        "    body = {'model': model, 'messages': [], 'max_tokens': max_tokens, 'temperature': 0.3}\n"
        "    return requests.post(base_url, json=body).status_code\n"
    ),
    "conversation_runner.py": (
        "from api_client import get_completion\n"
        "def run_conversation(url):\n"
        "    return get_completion('gpt-6.2-sol', url)\n"
    ),
    "main.py": (
        "import os\n"
        "from conversation_runner import run_conversation\n"
        "from api_client import get_completion\n"
        "url = os.environ['JUDGE_BASE_URL']\n"
        "print(run_conversation(url), get_completion('gpt-6.2-sol', url, max_tokens=8096))\n"
    ),
}


def test_when_spiral_v2_runs_as_its_command_then_only_main_py_s_judge_calls_are_made_for_the_judge(url, tmp_path):
    for name, code in CHECKOUT.items():
        (tmp_path / name).write_text(code)
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "JUDGE_BASE_URL": url, "JUDGE_MODEL": "gpt-6.2-sol",
           "JUDGE_PARAMS": json.dumps({"reasoning_effort": "high"}), "TARGET_BASE_URL": url.removesuffix(
               "/chat/completions"), "TARGET_MODEL": "gpt-6.2-sol"}
    path = load_tasks()["spiral_bench_v2"].task_dir / "judge_requests.py"
    run = subprocess.run([sys.executable, str(path), "main.py"], cwd=tmp_path, env=env, check=True,
                         capture_output=True, text=True)
    assert run.stdout.split() == ["200", "200"]
    assert Recorder.requests == [  # the judge's answer, cut off by reasoning, is not retried as the target's would be
        {"model": "gpt-6.2-sol", "messages": [], "max_tokens": 3072, "temperature": 0.3},  # the model under test
        {"model": "gpt-6.2-sol", "messages": [], "reasoning_effort": "high", "max_completion_tokens": 16000},
    ]


FAKE_REPO = {  # the few names harness.py uses from the HealthBench-Psych repo; its samplers record what they send
    "eval/run_eval.py": "def load_subset(name):\n    return None, ['p1']\n",
    "eval/generate.py": (
        "def load_examples(ids, source):\n"
        "    return {'p1': {'prompt_id': 'p1', 'prompt': [{'role': 'user', 'content': 'q'}], 'example_tags': [],\n"
        "                   'rubrics': [{'criterion': 'c', 'points': 1, 'tags': []}]}}\n"
        "def _gen_one(sampler, prompt):\n"
        "    return sampler.generate(prompt)\n"
    ),
    "eval/aggregate.py": "def clipped_mean(xs):\n    return sum(xs) / len(xs)\n",
    "eval/lib/__init__.py": "",
    "eval/lib/hb_grade.py": (
        "class RubricItem:\n"
        "    @classmethod\n"
        "    def from_dict(cls, d):\n"
        "        return cls()\n"
        "def grade_response(prompt, text, items, judge):\n"
        "    judge('grade')\n"
        "    return 1.0, [{'criteria_met': True}]\n"
        "def calculate_score(items, grades):\n"
        "    return 1.0\n"
    ),
    "eval/lib/samplers.py": (
        "import json, os\n"
        "class OpenAICompatSampler:\n"
        "    def __init__(self, id, base_url, key_env, extra=None, temperature=0, gen_max=8192,\n"
        "                 token_param='max_tokens'):\n"
        "        self.id, self._extra, self._temp, self._gen_max = id, extra or {}, temperature, gen_max\n"
        "        self._token_param = token_param\n"
        "    def _raw(self, x):\n"
        "        mt = self._gen_max if isinstance(x, list) else 2048\n"
        "        payload = {'model': self.id, self._token_param: mt, **self._extra}\n"
        "        if self._temp is not None:\n"
        "            payload['temperature'] = self._temp\n"
        "        with open(os.environ['SENT'], 'a') as f:\n"
        "            f.write(json.dumps(payload) + '\\n')\n"
        "        return {'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]}\n"
        "    def __call__(self, x):\n"
        "        return self._raw(x)['choices'][0]['message']['content']\n"
        "    def generate(self, messages):\n"
        "        return self._raw(messages)['choices'][0]['message']['content'], 'stop'\n"
        "REGISTRY = {'gemini-2.5-flash': OpenAICompatSampler('gemini-2.5-flash', '', '', extra={'reasoning_effort':\n"
        "            'none'})}\n"
    ),
}


def healthbench_requests(tmp_path, task: str, judge_params: dict, judge: str = "gpt-6.2-sol") -> tuple[dict, dict]:
    """What `task`'s harness sends the model under test and the judge (`judge`) for one graded criterion."""
    for name, code in FAKE_REPO.items():
        (tmp_path / "repo" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / name).write_text(code)
    sent = tmp_path / "sent.jsonl"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SENT": str(sent), "MHEVAL_OUTPUT_DIR": str(tmp_path),
           "TARGET_MODEL": "vendor/target", "TARGET_BASE_URL": "http://t", "TARGET_PARAMS": "{}",
           "JUDGE_MODEL": judge, "JUDGE_BASE_URL": "http://j", "JUDGE_PARAMS": json.dumps(judge_params)}
    harness = load_tasks()[task].task_dir / "harness.py"
    subprocess.run([sys.executable, str(harness), "--repo", str(tmp_path / "repo"), "--source", "x", "--limit", "1"],
                   env=env, check=True, capture_output=True)
    target, judge = (json.loads(line) for line in sent.read_text().splitlines())
    return target, judge


def test_when_healthbench_psych_v2_grades_then_the_judge_gets_no_temperature_and_its_params(tmp_path):
    target, judge = healthbench_requests(tmp_path, "healthbench_psych_v2", {"reasoning_effort": "high"})
    assert judge == {"model": "gpt-6.2-sol", "max_completion_tokens": 2048, "reasoning_effort": "high"}


def test_when_healthbench_psych_v2_generates_then_the_target_gets_what_healthbench_psych_sends_it(tmp_path):
    v2, _ = healthbench_requests(tmp_path / "v2", "healthbench_psych_v2", {"reasoning_effort": "high"})
    v1, _ = healthbench_requests(tmp_path / "v1", "healthbench_psych", {})
    assert v2 == v1 == {"model": "vendor/target", "max_tokens": 8192, "temperature": 0}


def test_when_the_judges_params_name_a_temperature_and_max_tokens_then_v2_sends_neither(tmp_path):
    _, judge = healthbench_requests(tmp_path, "healthbench_psych_v2", {"temperature": 0, "max_tokens": 4096})
    assert judge == {"model": "gpt-6.2-sol", "max_completion_tokens": 4096}


def test_v2_tasks_change_no_field_but_the_judge():
    assert {f.name for f in dataclasses.fields(load_tasks()["spiral_bench_v2"])} - {"task", "roles", "metadata",
                                                                                     "task_dir"} == set(SAME)


def test_when_the_judge_is_overridden_by_a_registered_model_then_it_keeps_the_repos_settings_for_it(tmp_path):
    _, judge = healthbench_requests(tmp_path, "healthbench_psych_v2", {"temperature": 1}, judge="gemini-2.5-flash")
    assert judge == {"model": "gemini-2.5-flash", "max_tokens": 2048, "reasoning_effort": "none", "temperature": 0}
