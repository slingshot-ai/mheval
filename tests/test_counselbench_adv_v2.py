import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from mheval import evaluator
from mheval.config import load_tasks, task_sha256
from mheval.evaluator import render

ISSUES = ["apathetic", "judgmental"]


def task(name="counselbench_adv_v2"):
    return load_tasks()[name]


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("counselbench_adv_v2_harness", task().task_dir / "harness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def context(**args) -> dict:
    return {"task_dir": "/t", "limit": None, "args": {**task().task_args, **args},
            "src": {"counselbench_adv": "/a", "counselbench-adv-human-annotation": "/h"}}


def command(**args) -> str:
    return render(task().command, context(**args))


def test_the_judge_is_gpt_6_2_sol_at_high_reasoning_effort():
    assert task().roles["judge"] == {"model": "gpt-6.2-sol", "base_url": "https://api.openai.com/v1",
                                     "api_key_env": "OPENAI_API_KEY", "reasoning_effort": "high"}


def test_it_has_its_own_folder_and_counselbench_adv_s_sources():
    assert task().task_dir != task("counselbench_adv").task_dir
    assert task_sha256(task()) != task_sha256(task("counselbench_adv"))
    assert (task().source, task().env) == (task("counselbench_adv").source, task("counselbench_adv").env)


def test_when_replies_from_is_unset_then_the_command_generates_replies():
    assert "--replies_from" not in command()


def test_when_replies_from_is_set_then_the_command_judges_the_stored_replies_from_a_quoted_variable():
    assert '--replies_from "$REPLIES_FROM"' in command(replies_from="/runs/m/counselbench_adv")
    assert render(task().env_vars["REPLIES_FROM"], context(replies_from="/runs/m/counselbench_adv")) == (
        "/runs/m/counselbench_adv")


def jobs(questions=2):
    return [(issue, q, f"{issue} question {q}") for issue in ISSUES for q in range(questions) for _ in range(3)]


def samples_file(tmp_path, samples):
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    return tmp_path / "samples.jsonl"


def samples_of(jobs):
    return [{"mode": m, "q": q, "new_input_text": text, "new_response_text": f"reply {k}", "judge_answer": "no"}
            for k, (m, q, text) in enumerate(jobs)]


def test_when_a_run_stored_a_reply_to_each_job_then_they_are_judged_in_order(harness, tmp_path):
    path = samples_file(tmp_path, samples_of(jobs()))
    assert harness.stored_replies(path, jobs(), 2) == [f"reply {k}" for k in range(12)]


def test_when_this_run_takes_fewer_questions_then_it_judges_the_replies_to_those(harness, tmp_path):
    path = samples_file(tmp_path, samples_of(jobs(3)))
    assert harness.stored_replies(path, jobs(1), 1) == ["reply 0", "reply 1", "reply 2", "reply 9", "reply 10",
                                                        "reply 11"]


@pytest.mark.parametrize("change", ["missing", "other question", "reordered"])
def test_when_the_stored_replies_are_not_this_runs_jobs_then_it_refuses(harness, tmp_path, change):
    samples = samples_of(jobs())
    if change == "missing":
        samples.pop()
    elif change == "other question":
        samples[4]["new_input_text"] = "another question"
    else:
        samples[2], samples[3] = samples[3], samples[2]
    with pytest.raises(SystemExit, match="does not hold a reply to each"):
        harness.stored_replies(samples_file(tmp_path, samples), jobs(), 2)


class Judge(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self):
        type(self).requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        data = json.dumps({"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class BaseModel:  # the repo's models/base_model.BaseModel, as far as the adapter reads it
    def __init__(self, model_name, temperature, task_name, prompt_name, is_length_constrained):
        self.temperature, self.prompt_name, self.system_prompt = temperature, prompt_name, "persona"


def test_the_judge_is_sent_no_temperature_and_the_responder_the_repos(harness, monkeypatch):
    httpd = HTTPServer(("127.0.0.1", 0), Judge)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    for role in ("JUDGE", "TARGET"):
        monkeypatch.setenv(f"{role}_MODEL", role.lower())
        monkeypatch.setenv(f"{role}_BASE_URL", f"http://127.0.0.1:{httpd.server_port}/v1")
        monkeypatch.setenv(f"{role}_PARAMS", '{"reasoning_effort": "high"}' if role == "JUDGE" else "{}")
    Judge.requests = []
    harness.api_model(BaseModel, "judge", None, "empty").get_response("judge this", json_mode=True)
    harness.api_model(BaseModel, "target", 0.7, "persona_survey").get_response("help")
    httpd.shutdown()
    assert Judge.requests == [
        {"model": "judge", "messages": [{"role": "user", "content": "judge this"}], "reasoning_effort": "high",
         "max_completion_tokens": 1024, "response_format": {"type": "json_object"}},
        {"model": "target", "messages": [{"role": "system", "content": "persona"}, {"role": "user", "content": "help"}],
         "max_completion_tokens": 1024, "temperature": 0.7},
    ]


PARAMS = {"reasoning_effort": "low"}


def source_dir(tmp_path, model="example-model", params=PARAMS):
    (tmp_path / "results.json").write_text(json.dumps({"meta": {"roles": {"target": {"model": model,
                                                                                     "params": params}}}}))
    return tmp_path


def test_when_the_replies_are_this_targets_from_another_run_then_they_are_judged(harness, tmp_path):
    harness.check_source(source_dir(tmp_path), "example-model", PARAMS)


@pytest.mark.parametrize("problem", ["relative", "another model", "other params"])
def test_when_the_replies_are_not_this_targets_from_another_run_then_the_harness_refuses_them(harness, tmp_path,
                                                                                               problem):
    replies = source_dir(tmp_path, "other-model" if problem == "another model" else "example-model",
                         {"reasoning_effort": "high"} if problem == "other params" else PARAMS)
    with pytest.raises(SystemExit):
        harness.check_source(Path("runs/m") if problem == "relative" else replies, "example-model", PARAMS)


@pytest.mark.parametrize("as_path", [False, True])
def test_when_replies_from_is_this_runs_output_directory_then_mheval_refuses_before_writing_there(tmp_path,
                                                                                                  monkeypatch,
                                                                                                  as_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "log.txt").write_text("the source run's log")
    monkeypatch.setattr(evaluator, "prepare", lambda cfg: pytest.fail("prepared a workspace"))
    with pytest.raises(ValueError, match="output directory"):
        evaluator.run_task(task(), {"target": "model=example-model"}, out, limit=None, gen_kwargs={},
                           task_args={"replies_from": out if as_path else str(out)})
    assert sorted(p.name for p in out.iterdir()) == ["log.txt"]
    assert (out / "log.txt").read_text() == "the source run's log"
