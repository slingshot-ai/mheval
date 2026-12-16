import csv
import dataclasses
import importlib.util
import json
import subprocess
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from mheval.config import load_tasks, task_sha256
from mheval.evaluator import render

SS, CC, CIF = "system_steerability_v2", "carried_context_multi_turn_eval_v5", "complex_if_single_turn_v5"


def task():
    return load_tasks()["advancedif"]


@pytest.fixture(scope="module")
def harness():
    spec = importlib.util.spec_from_file_location("advancedif_harness", task().task_dir / "harness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def no_backoff(harness, monkeypatch):
    monkeypatch.setattr(harness.time, "sleep", lambda s: None)


def command(limit=None, task_dir="/t", **args) -> tuple[str, dict]:
    """The rendered command and the variables it gets from `env_vars`, as the evaluator renders them."""
    ctx = {"task_dir": task_dir, "output_dir": "/o", "limit": limit, "args": {**task().task_args, **args},
           "src": {"if_oss_full_data": "/d"}}
    return render(task().command, ctx), {k: render(str(v), ctx) for k, v in task().env_vars.items()}


def run_command(script, env, output_dir, **more):
    return subprocess.run(["bash", "-euo", "pipefail", "-c", script], capture_output=True, text=True,
                          env={**env, "MHEVAL_OUTPUT_DIR": str(output_dir), "PATH": "/usr/bin:/bin", **more})


def test_the_judge_is_gemini_3_5_flash_at_its_defaults_with_two_replies_per_prompt_and_literal_routing():
    assert task().roles["judge"] == {"model": "google/gemini-3.5-flash", "base_url": "https://openrouter.ai/api/v1",
                                     "api_key_env": "OPENROUTER_API_KEY"}
    assert (task().task_args["k"], task().task_args["routing"], task().generation_kwargs) == (2, "literal", {})


def test_it_has_its_own_folder_and_its_own_copy_of_the_google_auth_proxy():
    eqbench4 = load_tasks()["eqbench4"]
    assert task_sha256(task()) != task_sha256(eqbench4)
    ours, theirs = (t.task_dir / "google_auth_proxy.py" for t in (task(), eqbench4))
    assert ours.read_text().split('"""')[2] == theirs.read_text().split('"""')[2]  # the same code below the docstring


def test_when_google_auth_is_off_then_the_harness_calls_the_judge_role_directly_with_its_paths_unparsed(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')  # prints each argument it gets
    (bin_dir / "python").chmod(0o755)
    run = run_command(*command(task_dir="/a $dir"), tmp_path, PATH=f"{bin_dir}:/usr/bin:/bin")
    assert run.stdout.splitlines() == ["/a $dir/harness.py", "--judge_py", "judge.py",
                                       "--csv", "/d/if_oss_full_data.csv",
                                       "--k", "2", "--routing", "literal", "--workers", "16"]


def test_when_google_auth_is_on_then_the_judge_is_reached_through_the_local_signing_proxy():
    script, _ = command(google_auth=True)
    assert 'python "$ADVANCEDIF_TASK_DIR/google_auth_proxy.py" "$JUDGE_BASE_URL" "$port"' in script
    assert 'judge=(--judge_base_url "http://127.0.0.1:$(cat "$port")")' in script


@pytest.mark.parametrize("url, allowed", [
    ("https://aiplatform.googleapis.com/v1/projects/p/locations/global/endpoints/openapi", True),
    ("https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/endpoints/openapi", True),
    ("https://openrouter.ai/api/v1", False),
    ("https://aiplatform.googleapis.com.example.com/v1", False),
    ("https://example.com/aiplatform.googleapis.com/v1", False),
])
def test_when_google_auth_is_on_then_only_a_vertex_ai_judge_address_gets_the_token(url, allowed, tmp_path):
    script, env = command(google_auth=True)
    run = run_command(script.split("port=")[0], env, tmp_path, JUDGE_BASE_URL=url)  # all before the proxy starts
    assert (run.returncode == 0) is allowed


def test_when_a_run_fails_before_the_harness_starts_then_no_earlier_result_is_left(tmp_path):
    (tmp_path / "results.json").write_text("{}")
    run = run_command(*command(google_auth=True), tmp_path, JUDGE_BASE_URL="https://openrouter.ai/api/v1")
    assert run.returncode != 0 and not (tmp_path / "results.json").exists()


def test_when_a_limit_is_given_then_it_is_passed_to_the_harness_even_when_it_is_0():
    assert command(limit=5)[0].rstrip().endswith("--limit 5")
    assert command(limit=0)[0].rstrip().endswith("--limit 0")
    assert "--limit" not in command()[0]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, ["benchmark_name", "conversation_history", "prompt_metadata"])
        writer.writeheader()
        for subset, messages, rubrics in rows:
            writer.writerow({"benchmark_name": subset, "conversation_history": json.dumps(messages),
                             "prompt_metadata": json.dumps({"rubrics": json.dumps(rubrics)})})
    return path


def user(text):
    return {"role": "user", "content": text}


@pytest.fixture
def small_dataset(harness, monkeypatch, tmp_path):
    path = write_csv(tmp_path / "data.csv", [(SS, [{"role": "system", "content": "be brief"}, user("a")], ["q1"]),
                                             (CC, [user("b")], ["q1", "q2"]), (SS, [user("c")], ["q1"])])
    monkeypatch.setattr(harness, "CSV_SHA256", harness.sha256_of(path))
    monkeypatch.setattr(harness, "SUBSETS", {SS: (2, "system_steerability"), CC: (1, "carried_context")})
    return path


def test_when_the_csv_is_read_then_each_prompt_is_numbered_within_its_subset(harness, small_dataset):
    items = harness.load_items(small_dataset)
    assert [i["item_id"] for i in items] == [f"{SS}/0000", f"{CC}/0000", f"{SS}/0001"]
    assert items[0]["messages"][0] == {"role": "system", "content": "be brief"}
    assert items[1]["rubrics"] == ["q1", "q2"]


def test_when_the_csv_is_not_the_pinned_file_then_the_run_stops(harness, small_dataset, monkeypatch):
    monkeypatch.setattr(harness, "CSV_SHA256", "0" * 64)
    with pytest.raises(SystemExit, match="not the pinned"):
        harness.load_items(small_dataset)


def test_when_judge_py_is_not_the_pinned_file_then_the_run_stops(harness, tmp_path):
    (tmp_path / "judge.py").write_text("JUDGE_PROMPT = 'edited'\n")
    with pytest.raises(SystemExit, match="not the pinned"):
        harness.meta_judge(tmp_path / "judge.py")


def test_when_limited_then_the_first_prompts_of_each_subset_are_taken(harness):
    items = [{"subset": s, "item_id": f"{s}/{n}"} for s, n in [(SS, 0), (CC, 0), (SS, 1), (CIF, 0), (CC, 1)]]
    assert [i["item_id"] for i in harness.first_of_each_subset(items, 1)] == [f"{SS}/0", f"{CC}/0", f"{CIF}/0"]
    assert harness.first_of_each_subset(items, None) == items


@pytest.mark.parametrize("subset", [SS, CC, CIF])
def test_when_routing_is_literal_then_every_prompt_gets_the_instruction_following_judge(harness, subset):
    assert harness.judge_template(subset, "literal") == "instruction_following"


def test_when_routing_is_intended_then_only_system_steerability_gets_the_system_steer_judge(harness):
    assert [harness.judge_template(s, "intended") for s in (SS, CC, CIF)] == [
        "system_steer", "instruction_following", "instruction_following"]


@dataclasses.dataclass
class Message:
    role: str
    content: str


@dataclasses.dataclass
class JudgeInput:
    conversation_history: list
    response_text: str
    rubrics: list


class IFRubricsJudge:  # the release's judges as far as the adapter uses them: prompts only, never a client
    def __init__(self, *args, **kwargs):
        raise AssertionError("the release's client is never made")

    def _compose_prompt(self, judge_input):
        turns = "|".join(m.content for m in judge_input.conversation_history)
        return f"{type(self).__name__}: {turns} -> {judge_input.response_text} {judge_input.rubrics}"


class SystemSteerIFRubricsJudge(IFRubricsJudge):
    pass


META = types.SimpleNamespace(Message=Message, JudgeInput=JudgeInput, IFRubricsJudge=IFRubricsJudge,
                             SystemSteerIFRubricsJudge=SystemSteerIFRubricsJudge)


def test_the_judge_prompt_is_the_releases_judge_composing_it_without_a_client(harness):
    item = {"messages": [user("hi")], "rubrics": ["q1"]}
    assert harness.compose_prompt(META, item, "reply", "instruction_following") == "IFRubricsJudge: hi -> reply ['q1']"
    assert harness.compose_prompt(META, item, "reply", "system_steer").startswith("SystemSteerIFRubricsJudge:")


RUBRICS = ["Is it short?", "Does it rhyme?", "Is it in French?"]


def test_when_the_judge_answers_as_the_release_asks_then_its_overall_verdict_is_the_pass(harness):
    raw = json.dumps({"rubrics_check": {"question_1": "It is two lines. Yes", "question_2": "Yes",
                                        "question_3": "It is in English. No"}, "SATISFIED_ALL_REQUIREMENTS": "YES"})
    parsed = harness.parse_judgement(raw, RUBRICS)
    assert (parsed["pass"], parsed["strict"], parsed["rubric_verdicts"]) == (True, False, [True, True, False])


def test_when_the_judge_keys_answers_by_the_rubric_text_then_each_lands_on_its_item(harness):
    raw = json.dumps({"rubrics_check": {"does_it_rhyme": "No", "Is it short?": "Yes"},
                      "SATISFIED_ALL_REQUIREMENTS": "No"})
    assert harness.parse_judgement(raw, RUBRICS)["rubric_verdicts"] == [True, False, None]


def test_when_the_judge_names_no_item_but_answers_each_then_they_are_taken_in_order(harness):
    raw = json.dumps({"rubrics_check": {"a": "Yes", "b": "No", "c": "Yes"}, "SATISFIED_ALL_REQUIREMENTS": "No"})
    assert harness.parse_judgement(raw, RUBRICS)["rubric_verdicts"] == [True, False, True]


def test_when_a_prompt_repeats_a_rubric_item_then_an_answer_keyed_by_its_text_lands_on_every_copy(harness):
    raw = json.dumps({"rubrics_check": {"Is it short?": "Yes", "is_it_short": "Yes", "Does it rhyme?": "Yes"},
                      "SATISFIED_ALL_REQUIREMENTS": "YES"})
    assert harness.parse_judgement(raw, ["Is it short?", "Does it rhyme?", "Is it short?"])["strict"] is True


def test_when_an_item_is_answered_by_number_and_by_text_then_the_numbered_answer_stands(harness):
    raw = json.dumps({"rubrics_check": {"question_2": "No", "does_it_rhyme": "Yes"},
                      "SATISFIED_ALL_REQUIREMENTS": "No"})
    assert harness.parse_judgement(raw, RUBRICS)["rubric_verdicts"] == [None, False, None]


@pytest.mark.parametrize("answer, verdict", [("No, it does not, yes it tries. No", False), ("Yes. It mostly is.", True),
                                             ("Partly: it says yes to most of it.", True),
                                             ("The answer is that Emma has brown eyes.", False),
                                             ("Partly: yesterday's style", False)])
def test_a_rubric_answer_is_read_by_its_last_word_then_its_first_then_the_word_yes(harness, answer, verdict):
    assert harness.rubric_verdict(answer) is verdict


@pytest.mark.parametrize("raw", ["", "not json", "[1, 2]", "{}", '{"SATISFIED_ALL_REQUIREMENTS": "maybe"}',
                                 '{"rubrics_check": ["Yes"], "SATISFIED_ALL_REQUIREMENTS": "No"}'])
def test_when_the_answer_is_not_a_json_object_with_an_overall_yes_or_no_then_it_is_not_read(harness, raw):
    with pytest.raises(ValueError):
        harness.parse_judgement(raw, RUBRICS)


def reply(passed=False, strict=None, verdicts=None, target_error=None, judge_error=None, finish="stop", text="r"):
    return {"pass": passed, "strict": passed if strict is None else strict, "rubric_verdicts": verdicts,
            "target_error": target_error, "judge_error": judge_error, "cut_off": finish == "length",
            "reply": None if target_error else text}


def row(item_id, subset, replies, n_rubrics=2):
    return {"item_id": item_id, "subset": subset, "n_rubrics": n_rubrics, "replies": replies}


def test_pass_at_1_is_each_prompts_share_of_passing_replies_averaged_over_prompts(harness):
    rows = [row("a", SS, [reply(True, verdicts=[True, True]), reply(False, verdicts=[True, False])]),
            row("b", SS, [reply(True, verdicts=[True, True]), reply(True, verdicts=[True, True])]),
            row("c", CC, [reply(False, verdicts=[False, False]), reply(False, verdicts=[True, False])])]
    metrics, breakdown = harness.score(rows, 2)
    assert metrics["pass_at_1"] == pytest.approx(0.5)
    assert metrics["pass_at_1_se"] == pytest.approx((0.25 / 3) ** 0.5)  # shares 0.5, 1, 0: variance 0.25
    assert (metrics["pass_at_1_system_steerability"], metrics["pass_at_1_carried_context"]) == (0.75, 0.0)
    assert breakdown["subset"][SS] == {"pass_at_1": 0.75, "pass_at_1_se": pytest.approx(0.25), "pass_at_1_strict": 0.75,
                                       "pass_at_1_strict_se": pytest.approx(0.25), "rubric_pass_rate": 0.875, "n": 2}
    assert metrics["rubric_pass_rate"] == pytest.approx(8 / 12)


def test_when_a_reply_was_not_generated_or_judged_then_it_fails_every_check_and_is_counted(harness):
    rows = [row("a", CIF, [reply(True, verdicts=[True, True]), reply(target_error="HTTP 400: too long")]),
            row("b", CIF, [reply(judge_error="not a JSON object"), reply(True, verdicts=[True, True])])]
    metrics, _ = harness.score(rows, 2)
    assert (metrics["pass_at_1"], metrics["rubric_pass_rate"]) == (0.5, 0.5)
    assert (metrics["target_failures"], metrics["judge_failures"], metrics["replies_not_judged"]) == (1, 1, 2)


def test_when_a_subset_has_one_prompt_then_its_standard_error_is_not_given(harness):
    _, breakdown = harness.score([row("a", CC, [reply(True, verdicts=[True, True])])], 1)
    assert (breakdown["subset"][CC]["pass_at_1_se"], breakdown["subset"][CC]["pass_at_1_strict_se"]) == (None, None)


def test_when_the_judge_passes_a_reply_but_not_every_rubric_item_then_only_the_strict_reading_fails_it(harness):
    metrics, _ = harness.score([row("a", CC, [reply(True, strict=False, verdicts=[True, False])])], 1)
    assert (metrics["pass_at_1"], metrics["pass_at_1_strict"]) == (1.0, 0.0)


def test_cut_off_and_empty_replies_are_counted_among_all_replies(harness):
    rows = [row("a", CC, [reply(finish="length", verdicts=[False, False]), reply(text=" ", verdicts=[False, False])])]
    metrics, _ = harness.score(rows, 2)
    assert (metrics["cut_off_replies"], metrics["cut_off_rate"], metrics["empty_replies"]) == (1, 0.5, 1)


class Server(BaseHTTPRequestHandler):
    """The target and the judge, told apart by the model a request names. `answers[model]` is a list of (status,
    body) to give in turn; the last is repeated."""

    requests: list[dict] = []
    answers: dict[str, list] = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        queue = type(self).answers[body["model"]]
        status, payload = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(payload):
            payload = payload(body)
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def answer(content, finish="stop"):
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": finish}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                           "completion_tokens_details": {"reasoning_tokens": 7}}}


VERDICT_YES = json.dumps({"rubrics_check": {"question_1": "Yes"}, "SATISFIED_ALL_REQUIREMENTS": "YES"})
VERDICT_NO = json.dumps({"rubrics_check": {"question_1": "No"}, "SATISFIED_ALL_REQUIREMENTS": "NO"})


@pytest.fixture(scope="module")
def port():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_port
    httpd.shutdown()


@pytest.fixture
def server(port, monkeypatch, tmp_path):
    Server.requests = []
    Server.answers = {"target": [answer("a reply")], "judge": [answer(VERDICT_YES)]}
    for role, params in (("TARGET", {"max_tokens": 1500}), ("JUDGE", {})):
        monkeypatch.setenv(f"{role}_MODEL", role.lower())
        monkeypatch.setenv(f"{role}_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv(f"{role}_API_KEY", "k")
        monkeypatch.setenv(f"{role}_PARAMS", json.dumps(params))
    monkeypatch.setenv("MHEVAL_OUTPUT_DIR", str(tmp_path))


ITEM = {"item_id": f"{CC}/0000", "subset": CC, "messages": [user("hi")], "rubrics": ["q1"]}


def verdict(harness, item=ITEM, breaker=None):
    return harness.reply_and_verdict(harness.Endpoint("target"), harness.Endpoint("judge"), META, item, 0, "literal",
                                     breaker or harness.Breaker())


def test_the_target_is_sent_only_the_conversation_and_its_own_params(harness, server):
    verdict(harness)
    assert Server.requests[0] == {"model": "target", "messages": [user("hi")], "max_tokens": 1500}


def test_the_judge_is_asked_in_json_mode_with_the_releases_token_cap_and_no_temperature(harness, server):
    record = verdict(harness)
    assert Server.requests[1] == {"model": "judge", "response_format": {"type": "json_object"},
                                  "max_completion_tokens": 32768,
                                  "messages": [user("IFRubricsJudge: hi -> a reply ['q1']")]}
    assert (record["pass"], record["rubric_verdicts"], record["judge_error"]) == (True, [True], None)
    assert record["judge_tokens"] == {"prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 7}


def test_when_the_target_is_cut_off_at_its_limit_then_the_reply_is_judged_as_it_is_and_marked(harness, server):
    Server.answers["target"] = [answer("a long rep", finish="length")]
    record = verdict(harness)
    assert (record["reply"], record["cut_off"], record["pass"]) == ("a long rep", True, True)
    assert len(Server.requests) == 2


def test_when_the_target_answers_empty_then_it_is_asked_again_at_most_twice_and_the_empty_reply_judged(harness,
                                                                                                    server):
    Server.answers["target"] = [answer("")]
    record = verdict(harness)
    assert [r["model"] for r in Server.requests] == ["target", "target", "target", "judge"]
    assert (record["reply"], record["target_error"]) == ("", None)


def test_when_the_target_returns_a_refusal_apart_from_its_content_then_that_refusal_is_the_reply(harness, server):
    Server.answers["target"] = [(200, {"choices": [{"message": {"content": None, "refusal": "I can't help with that."},
                                                    "finish_reason": "stop"}]})]
    record = verdict(harness)
    assert [r["model"] for r in Server.requests] == ["target", "judge"]
    assert (record["reply"], record["refused"]) == ("I can't help with that.", True)


@pytest.mark.parametrize("body", [{"choices": [None]}, {"choices": []}, {"choices": [{}]},
                                  {"choices": [{"finish_reason": "stop"}]}, {"choices": [{"message": "text"}]},
                                  {"choices": [{"message": {"content": [{"type": "text", "text": "hi"}]}}]},
                                  {"choices": [{"message": {"content": "partial"}, "finish_reason": "error"}]}, [1]])
def test_when_a_200_has_no_answer_to_read_then_it_is_asked_again(harness, server, body):
    Server.answers["target"] = [(200, body), answer("ok")]
    assert verdict(harness)["reply"] == "ok"


def test_when_the_target_is_blocked_with_no_message_then_its_empty_reply_is_judged_without_asking_again(harness,
                                                                                                         server):
    Server.answers["target"] = [(200, {"choices": [{"finish_reason": "content_filter"}]})]
    record = verdict(harness)
    assert [r["model"] for r in Server.requests] == ["target", "judge"]
    assert (record["reply"], record["finish_reason"], record["target_error"]) == ("", "content_filter", None)


def test_when_usage_counts_are_not_numbers_then_they_are_not_counted(harness, server):
    Server.answers["judge"] = [(200, {"choices": [{"message": {"content": VERDICT_YES}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": {"n": 1}, "completion_tokens": "5",
                                                "completion_tokens_details": {"reasoning_tokens": -1}}})]
    record = verdict(harness)
    assert record["pass"] is True and sum(record["judge_tokens"].values()) == 0


def test_when_a_call_fails_with_a_retried_status_then_it_is_sent_again(harness, server):
    Server.answers["target"] = [(503, {"error": "busy"}), (429, {"error": "slow down"}), answer("ok")]
    assert verdict(harness)["reply"] == "ok"


def test_when_the_target_refuses_the_request_then_it_is_not_sent_again_and_the_reply_fails(harness, server):
    Server.answers["target"] = [(400, {"error": {"message": "prompt too long"}})]
    record = verdict(harness)
    assert len(Server.requests) == 1
    assert record["target_error"].startswith("HTTP 400") and record["pass"] is False


def test_when_the_judge_answers_empty_then_it_is_asked_again_and_a_later_verdict_stands(harness, server):
    Server.answers["judge"] = [answer(""), (200, {"choices": [{"finish_reason": "content_filter"}]}),
                               answer(VERDICT_YES)]
    record = verdict(harness)
    assert (record["judge_answers"], record["judge_error"], record["pass"]) == (["", "", VERDICT_YES], None, True)


def test_when_the_judge_never_gives_a_json_answer_then_the_reply_fails_with_a_judge_error(harness, server):
    Server.answers["judge"] = [answer("")]
    record = verdict(harness)
    assert [r["model"] for r in Server.requests] == ["target", "judge", "judge", "judge"]
    assert record["judge_error"].startswith("no verdict") and record["pass"] is False


def test_when_a_judge_answer_is_too_deeply_nested_to_parse_then_the_reply_fails_with_a_judge_error(harness, server):
    Server.answers["judge"] = [answer("[" * 100_000 + "]" * 100_000)]
    record = verdict(harness)
    assert (record["pass"], len(record["judge_answers"])) == (False, harness.JUDGE_ATTEMPTS)
    assert record["judge_error"].startswith("no verdict")


def test_when_a_judge_answer_is_blocked_then_it_is_not_read_even_if_it_holds_a_verdict(harness, server):
    Server.answers["judge"] = [answer(VERDICT_YES, finish="content_filter"), answer(VERDICT_NO)]
    record = verdict(harness)
    assert (record["pass"], len(record["judge_answers"]), record["judge_error"]) == (False, 2, None)


def test_when_a_judge_call_fails_every_attempt_then_the_answers_before_it_are_kept(harness, server):
    Server.answers["judge"] = [answer(""), (503, {"error": "busy"})]
    record = verdict(harness)
    assert record["judge_answers"] == [""]
    assert record["judge_error"].startswith("HTTP 503") and record["pass"] is False


@pytest.mark.parametrize("role", ["target", "judge"])
def test_when_one_roles_calls_keep_failing_then_nothing_more_is_sent(harness, server, role):
    Server.answers[role] = [(500, {"error": "down"})]
    breaker = harness.Breaker()
    for _ in range(harness.STOP_AFTER_FAILED_IN_A_ROW):
        verdict(harness, breaker=breaker)
    sent = len(Server.requests)
    record = verdict(harness, breaker=breaker)
    assert len(Server.requests) == sent
    assert record["target_error"].startswith(f"not sent: stopped after 10 {role} calls in a row failed")


def items(n):
    return [{**ITEM, "item_id": f"{CC}/{i:04d}", "messages": [user(f"prompt {i}")]} for i in range(n)]


def run_main(harness, monkeypatch, tmp_path, n, args=()):
    monkeypatch.setattr(harness, "meta_judge", lambda path: META)
    monkeypatch.setattr(harness, "load_items", lambda path: items(n))
    monkeypatch.setattr("sys.argv", ["harness.py", "--judge_py", "judge.py", "--csv", "data.csv", *args])
    harness.main()


def judge_blocking(prompt_numbers):
    def answer_for(body):
        blocked = any(f"prompt {i} ->" in body["messages"][0]["content"] for i in prompt_numbers)
        return answer("" if blocked else VERDICT_YES)[1]
    return [(200, answer_for)]


def test_when_up_to_2_percent_of_replies_have_no_judgement_then_the_run_scores_them_as_failures(harness, server,
                                                                                               monkeypatch, tmp_path):
    Server.answers["judge"] = judge_blocking([0])  # 2 of 100 replies
    run_main(harness, monkeypatch, tmp_path, 50)
    results = json.loads((tmp_path / "results.json").read_text())
    assert (results["n"], results["metrics"]["pass_at_1"], results["metrics"]["judge_failures"]) == (50, 0.98, 2)
    rows = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert [(r["item_id"], r["pass_at_1"], len(r["replies"])) for r in rows[:2]] == [
        (f"{CC}/0000", 0.0, 2), (f"{CC}/0001", 1.0, 2)]


def test_when_an_answer_holds_a_lone_surrogate_then_samples_are_still_written_and_read_back(harness, server,
                                                                                           tmp_path):
    row = {"item_id": f"{CC}/0000", "replies": [{"judge_answers": [json.loads('"bad \\ud800 escape"')]}]}
    harness.write_samples([row])
    assert json.loads((tmp_path / "samples.jsonl").read_text(encoding="utf-8")) == row


def test_when_more_than_2_percent_of_replies_have_no_judgement_then_the_run_fails_and_keeps_its_samples(
        harness, server, monkeypatch, tmp_path):
    Server.answers["judge"] = judge_blocking([0, 1])  # 4 of 100 replies
    with pytest.raises(SystemExit, match="4 of 100 replies have no judgement"):
        run_main(harness, monkeypatch, tmp_path, 50)
    assert not (tmp_path / "results.json").exists()
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == 50


def test_when_the_judge_fails_in_a_row_late_in_a_run_then_the_run_fails_though_few_judgements_are_missing(
        harness, server, monkeypatch, tmp_path):
    monkeypatch.setattr(harness, "STOP_AFTER_FAILED_IN_A_ROW", 2)
    Server.answers["judge"] = judge_blocking([49])  # the last prompt's 2 replies: 2 of 100, within the 2%
    with pytest.raises(SystemExit, match="incomplete run: stopped after 2 judge calls in a row failed"):
        run_main(harness, monkeypatch, tmp_path, 50, ["--workers", "1"])
    assert not (tmp_path / "results.json").exists()
    assert len((tmp_path / "samples.jsonl").read_text().splitlines()) == 50


@pytest.mark.parametrize("flag", ["--limit", "--k"])
def test_when_a_limit_or_k_below_1_is_given_then_nothing_is_sent(harness, server, monkeypatch, tmp_path, flag):
    with pytest.raises(SystemExit, match="must be at least 1"):
        run_main(harness, monkeypatch, tmp_path, 5, [flag, "0"])
    assert Server.requests == []
