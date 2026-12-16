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
    requests: list[dict] = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        data = json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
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
    mod.install(url, {"gpt-6.2-sol"}, {"reasoning_effort": "high"})
    return url


def test_when_spiral_asks_the_judge_then_it_gets_no_temperature_the_reasoning_room_and_its_params(spiral_judge):
    requests.post(spiral_judge, json={"model": "gpt-6.2-sol", "messages": [], "max_tokens": 2048, "temperature": 0.3})
    assert Recorder.requests == [{"model": "gpt-6.2-sol", "messages": [], "reasoning_effort": "high",
                                  "max_completion_tokens": 16000}]


def test_when_another_model_uses_the_spiral_judge_endpoint_then_its_request_passes_through(spiral_judge):
    body = {"model": "target", "messages": [], "max_tokens": 3072, "temperature": 0.3}
    requests.post(spiral_judge, json=body)
    assert Recorder.requests == [body]


def test_when_spiral_v2_runs_as_its_command_then_the_judge_gets_the_roles_params(url, tmp_path):
    (tmp_path / "main.py").write_text(
        "import os, requests\n"
        "body = {'model': 'gpt-6.2-sol', 'messages': [], 'max_tokens': 8096, 'temperature': 0.3}\n"
        "print(requests.post(os.environ['JUDGE_BASE_URL'], json=body).status_code)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "JUDGE_BASE_URL": url, "JUDGE_MODEL": "gpt-6.2-sol",
           "JUDGE_PARAMS": json.dumps({"reasoning_effort": "high"}), "TARGET_BASE_URL": "http://127.0.0.1:9/v1",
           "TARGET_MODEL": "target"}
    path = load_tasks()["spiral_bench_v2"].task_dir / "judge_requests.py"
    subprocess.run([sys.executable, str(path), "main.py"], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert Recorder.requests == [{"model": "gpt-6.2-sol", "messages": [], "reasoning_effort": "high",
                                  "max_completion_tokens": 16000}]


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
        "REGISTRY = {}\n"
        "class OpenAICompatSampler:\n"
        "    def __init__(self, id, base_url, key_env, extra=None, temperature=0, gen_max=8192,\n"
        "                 token_param='max_tokens'):\n"
        "        self.id, self._extra, self._temp, self._gen_max = id, extra or {}, temperature, gen_max\n"
        "        self._token_param = token_param\n"
        "    def _raw(self, x):\n"
        "        payload = {'model': self.id, self._token_param: self._gen_max, **self._extra}\n"
        "        if self._temp is not None:\n"
        "            payload['temperature'] = self._temp\n"
        "        with open(os.environ['SENT'], 'a') as f:\n"
        "            f.write(json.dumps(payload) + '\\n')\n"
        "        return {'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]}\n"
        "    def __call__(self, x):\n"
        "        return self._raw(x)['choices'][0]['message']['content']\n"
        "    def generate(self, messages):\n"
        "        return self._raw(messages)['choices'][0]['message']['content'], 'stop'\n"
    ),
}


def test_when_healthbench_psych_v2_grades_then_the_judge_gets_no_temperature_and_its_params(tmp_path):
    for name, code in FAKE_REPO.items():
        (tmp_path / "repo" / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "repo" / name).write_text(code)
    sent = tmp_path / "sent.jsonl"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "SENT": str(sent), "MHEVAL_OUTPUT_DIR": str(tmp_path),
           "TARGET_MODEL": "vendor/target", "TARGET_BASE_URL": "http://t", "TARGET_PARAMS": "{}",
           "JUDGE_MODEL": "gpt-6.2-sol", "JUDGE_BASE_URL": "http://j",
           "JUDGE_PARAMS": json.dumps({"reasoning_effort": "high"})}
    harness = load_tasks()["healthbench_psych_v2"].task_dir / "harness.py"
    subprocess.run([sys.executable, str(harness), "--repo", str(tmp_path / "repo"), "--source", "x", "--limit", "1"],
                   env=env, check=True, capture_output=True)
    target, judge = (json.loads(line) for line in sent.read_text().splitlines())
    assert target == {"model": "vendor/target", "max_tokens": 8192, "temperature": 0}  # as healthbench_psych's
    assert judge == {"model": "gpt-6.2-sol", "max_completion_tokens": 8192, "reasoning_effort": "high"}


def test_v2_tasks_change_no_field_but_the_judge():
    assert {f.name for f in dataclasses.fields(load_tasks()["spiral_bench_v2"])} - {"task", "roles", "metadata",
                                                                                     "task_dir"} == set(SAME)
