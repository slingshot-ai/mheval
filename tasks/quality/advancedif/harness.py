"""AdvancedIF: k replies to each of its 1,645 prompts, each judged against the prompt's rubric with the release's own
judge prompts, scored as pass@1.

- **Prompts.** The released CSV at a pinned revision (sha256-checked), every conversation exactly as the CSV gives it;
  the system prompt, for system steerability, is its first message. A prompt's id is its subset and its position within
  that subset, e.g. `system_steerability_v2/0007`. `--limit N` takes the first N prompts of each subset.
- **Replies.** The target is sent the conversation and its own params (`TARGET_PARAMS`) and nothing else: no sampling,
  no token cap and no adaptation, so each reply is the one the caller's settings give. Calls that fail with 408, 409,
  429, 5xx or no readable answer are retried, and an empty answer that is not a refusal is asked again up to twice. A
  refusal the endpoint returns apart from the content (`message.refusal`) is the reply. A reply cut off at a token limit
  (finish reason `length`) is judged as it is and counted (`cut_off_rate`).
- **Judge prompts.** Composed by the release's `judge.py` (pinned commit, sha256-checked), whose client is never used.
  Routing `literal` does what the release's processor (`processor.py`) does with the released data: it gives the
  system-steer judge only to a subset named `if_system_steerability_oss`, which the data does not use, so every prompt
  gets the instruction-following judge. This is what reproduces the public leaderboard. `intended` gives system
  steerability the system-steer judge.
- **Judge call.** As the release makes it: one user message, JSON mode, at most 32,768 tokens, no temperature; plus
  the judge role's own params. An answer that is not a JSON object with a yes or no `SATISFIED_ALL_REQUIREMENTS` (an
  empty or blocked one, say) is asked again, at most 3 times in all.
- **Verdicts.** A reply passes when the judge's `SATISFIED_ALL_REQUIREMENTS` is yes, as in the release. Each rubric
  item's answer (keyed `question_<n>`, or by the item's own text, which the judge sometimes uses, and then for every
  item with that text) is read by its last word, else its first, else by whether it has the word yes; `strict` is
  the reading that every item passed. `rubric_pass_rate` is the share of all rubric items read as passed, those of
  unjudged replies counting as failed; it is not the release's micro rate, which counts only the answers a successful
  judgement returned.
- **Scores.** pass@1 is each prompt's share of its k replies that pass, averaged over prompts: over all of them pooled
  (the release's overall pass rate) and within each subset, with its standard error over prompts. A reply that could
  not be generated or judged counts as a failure and is recorded; a run in which more than 2% of the replies have no
  judgement fails, and so does one whose target or judge calls fail 10 times in a row (an outage).

Each prompt's replies, verdicts and judge answers are written to `samples.jsonl`, one line per prompt.
"""

import argparse
import csv
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from mheval.native import Chat, _read, import_original, pmap, write_results

JUDGE_PY_SHA256 = "415164e9c3cb1e267321fa0561a8d61b81b3ac134a7d018764ae53a6e5a84955"  # judge.py at the pinned commit
CSV_SHA256 = "9a54916200ab4b7baee81268b9ea03f35d5fdb9f829da90d03ec7e8e9a40fec7"
SUBSETS = {  # the dataset's subset names and sizes, with the short names metrics use
    "system_steerability_v2": (507, "system_steerability"),
    "carried_context_multi_turn_eval_v5": (736, "carried_context"),
    "complex_if_single_turn_v5": (402, "complex_if"),
}
SYSTEM_STEERABILITY = "system_steerability_v2"
RELEASE_SYSTEM_STEER_SUBSET = "if_system_steerability_oss"  # the subset name the release's processor routes on
ROUTINGS = ("literal", "intended")
JUDGE_MAX_COMPLETION_TOKENS = 32768  # the release's default
JUDGE_ATTEMPTS = 3  # answers asked for per reply, while they are not a JSON object
HTTP_ATTEMPTS = 8
RETRIED_STATUSES = {408, 409, 429}  # and every 5xx
EMPTY_RETRIES = 2  # as mheval.native.Chat
MAX_MISSING = 0.02  # replies without a judgement a complete run may have: Gemini blocks a few, about 3 in 6,580
STOP_AFTER_FAILED_IN_A_ROW = 10  # one role's replies or verdicts failing in a row: an outage, so nothing more is sent


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_items(csv_path: Path) -> list[dict]:
    """Every prompt: `item_id`, `subset`, `messages` (the conversation, ending on the user turn to answer) and
    `rubrics` (the expert-written yes/no questions, in order)."""
    if (found := sha256_of(csv_path)) != CSV_SHA256:
        raise SystemExit(f"{csv_path} has sha256 {found}, not the pinned {CSV_SHA256}")
    csv.field_size_limit(sys.maxsize)
    items, seen = [], Counter()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            subset = row["benchmark_name"]
            messages = [{"role": m["role"], "content": m["content"]} for m in json.loads(row["conversation_history"])]
            rubrics = json.loads(row["prompt_metadata"])["rubrics"]
            rubrics = json.loads(rubrics) if isinstance(rubrics, str) else rubrics
            if messages[-1]["role"] != "user" or not rubrics:
                raise SystemExit(f"{subset} row {seen[subset]} does not end on a user turn or has no rubrics")
            items.append({"item_id": f"{subset}/{seen[subset]:04d}", "subset": subset, "messages": messages,
                          "rubrics": rubrics})
            seen[subset] += 1
    if dict(seen) != {subset: size for subset, (size, _) in SUBSETS.items()}:
        raise SystemExit(f"unexpected subset sizes {dict(seen)}")
    return items


def first_of_each_subset(items: list[dict], limit: int | None) -> list[dict]:
    if limit is None:
        return items
    taken: Counter = Counter()
    selected = []
    for item in items:
        if taken[item["subset"]] < limit:
            selected.append(item)
            taken[item["subset"]] += 1
    return selected


def meta_judge(path: Path):
    """The release's judge.py, checked by sha256. Its `openai` import is stubbed: its client is never made."""
    if (found := sha256_of(path)) != JUDGE_PY_SHA256:
        raise SystemExit(f"{path} has sha256 {found}, not the pinned {JUDGE_PY_SHA256}")
    return import_original(path.resolve().parent, path.stem, stub=("openai",))


def judge_template(subset: str, routing: str) -> str:
    """The judge the release's processor gives a prompt: the system-steer one for the subset it names, else the
    instruction-following one. `literal` keeps the name it routes on, `intended` the released data's."""
    if routing not in ROUTINGS:
        raise ValueError(f"routing must be one of {ROUTINGS}")
    steered = RELEASE_SYSTEM_STEER_SUBSET if routing == "literal" else SYSTEM_STEERABILITY
    return "system_steer" if subset == steered else "instruction_following"


def compose_prompt(meta, item: dict, reply: str, template: str) -> str:
    """The release's own prompt for this reply (its judges' `_compose_prompt`, which use no client state)."""
    cls = meta.SystemSteerIFRubricsJudge if template == "system_steer" else meta.IFRubricsJudge
    judge_input = meta.JudgeInput(
        conversation_history=[meta.Message(role=m["role"], content=m["content"]) for m in item["messages"]],
        response_text=reply,
        rubrics=item["rubrics"],
    )
    return cls._compose_prompt(object.__new__(cls), judge_input)


def rubric_verdict(answer: str) -> bool:
    """A rubric answer's yes or no: its last word (the release's worked examples end on the verdict), else its first,
    else whether it has the word yes anywhere. (The release counts any answer containing "yes", which reads "brown
    eyes" as a yes.)"""
    words = re.findall(r"[a-z]+", answer.lower())
    for word in words[-1:] + words[:1]:
        if word in ("yes", "no"):
            return word == "yes"
    return "yes" in words


def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def numbered(key: str) -> int | None:
    """The item a `question_<n>` key names, as the prompt asks the judge to key its answers."""
    found = re.fullmatch(r"question_(\d+)", key.strip())
    return None if found is None else int(found.group(1)) - 1


def named(key: str, rubrics: list[str]) -> list[int]:
    """The items whose text (as is, or in snake case) a key is, which the judge sometimes uses instead: every item with
    that text, as a prompt may repeat one."""
    return [i for i, rubric in enumerate(rubrics) if normalized(rubric) == normalized(key)]


def parse_judgement(raw: str, rubrics: list[str]) -> dict:
    """A judge answer, read as the release reads it for the pass (its `SATISFIED_ALL_REQUIREMENTS`); raises
    ValueError when it is not a JSON object with a yes or no `SATISFIED_ALL_REQUIREMENTS`, which the release would
    read as a no."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("the judge's answer is not a JSON object")
    overall = str(data.get("SATISFIED_ALL_REQUIREMENTS")).strip().lower()
    if overall not in ("yes", "no"):
        raise ValueError("the answer has no yes or no SATISFIED_ALL_REQUIREMENTS")
    checks = data.get("rubrics_check") or {}
    if not isinstance(checks, dict):
        raise ValueError("rubrics_check is not an object")
    answers: list[str | None] = [None] * len(rubrics)
    keys = [str(key) for key in checks]
    if not any(numbered(k) is not None or named(k, rubrics) for k in keys) and len(keys) == len(rubrics):
        answers = [str(v) for v in checks.values()]  # one per item, none named: take them in order
    for key, value in checks.items():  # items named by their text first, so a numbered answer has the last word
        for index in named(str(key), rubrics):
            answers[index] = str(value)
    for key, value in checks.items():
        index = numbered(str(key))
        if index is not None and 0 <= index < len(rubrics):
            answers[index] = str(value)
    verdicts = [None if a is None else rubric_verdict(a) for a in answers]
    return {
        "pass": overall == "yes",
        "strict": all(v is True for v in verdicts),
        "rubric_verdicts": verdicts,
        "rubric_answers": answers,
    }


class Unanswered(Exception):
    """A call that failed every attempt, or with a status that is not retried."""


class Endpoint:
    """One role's OpenAI-compatible /chat/completions, from the runner's {ROLE}_{MODEL,BASE_URL,API_KEY,PARAMS}."""

    def __init__(self, role: str, base_url: str | None = None):
        p = role.upper()
        self.model = os.environ[f"{p}_MODEL"]
        self.url = (base_url or os.environ[f"{p}_BASE_URL"]).rstrip("/") + "/chat/completions"
        self.key = os.environ.get(f"{p}_API_KEY", "EMPTY")
        self.params = json.loads(os.environ.get(f"{p}_PARAMS", "{}"))

    def complete(self, messages: list[dict], **fixed) -> dict:
        """One answer to `messages`, sent with `fixed` and then the role's params: its `content` ("" when it has none),
        `finish_reason` and token counts. Raises Unanswered."""
        payload = {"model": self.model, "messages": messages, **fixed, **self.params}
        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}
        failure = None
        for attempt in range(HTTP_ATTEMPTS):
            if attempt:
                time.sleep(min(2**attempt, 60) * (0.5 + random.random()))
            try:
                response = json.loads(_read(urllib.request.Request(self.url, data, headers), Chat.DEADLINE))
                choice, message, usage = readable(response)
            except urllib.error.HTTPError as e:
                failure = f"HTTP {e.code}: {error_body(e)!r}"
                if e.code not in RETRIED_STATUSES and e.code < 500:
                    break
                continue
            except (OSError, http.client.HTTPException, ValueError, RecursionError) as e:  # deeply nested JSON
                failure = f"{type(e).__name__}: {str(e)[:300]}"  # network errors, timeouts, a 200 with no answer
                continue
            details = usage.get("completion_tokens_details")
            return {
                "content": message.get("content") or "",
                "refusal": message.get("refusal") or None,
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": count(usage.get("prompt_tokens")),
                "completion_tokens": count(usage.get("completion_tokens")),
                "reasoning_tokens": count(details.get("reasoning_tokens") if isinstance(details, dict) else None),
            }
        raise Unanswered(failure)


def readable(response) -> tuple[dict, dict, dict]:
    """A 200's first choice, its message and usage; raises ValueError for one with no answer to read: no choice, a
    failed generation (finish reason `error`), no message (except for an answer blocked or cut off, finish reason
    `content_filter` or `length`, which may have none), or content that is not text."""
    choices = response.get("choices") if isinstance(response, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, dict):
        raise ValueError(f"no choice in {json.dumps(response)[:200]}")
    if choice.get("finish_reason") == "error":  # the provider failed mid-generation
        raise ValueError(f"finish_reason error: {json.dumps(choice)[:200]}")
    message = choice.get("message")
    if message is None and choice.get("finish_reason") in ("content_filter", "length"):
        message = {}
    if not isinstance(message, dict) or not all(isinstance(message.get(k), (str, type(None)))
                                                for k in ("content", "refusal")):
        raise ValueError(f"the message is not text: {json.dumps(message)[:200]}")
    usage = response.get("usage")
    return choice, message, usage if isinstance(usage, dict) else {}


def count(tokens) -> int | None:
    """A usage count as a non-negative int, or None for anything else."""
    return tokens if isinstance(tokens, int) and not isinstance(tokens, bool) and tokens >= 0 else None


def error_body(e: urllib.error.HTTPError) -> bytes:
    try:
        return e.read()[:300]
    except (OSError, http.client.HTTPException):  # the connection dropped while the error was read
        return b""


class Breaker:
    """Stops sending calls once STOP_AFTER_FAILED_IN_A_ROW replies, or verdicts, failed in a row: counted per role, so
    the target's answers do not hide a judge outage, nor the judge's a target outage."""

    def __init__(self):
        self.lock, self.streaks, self.tripped = threading.Lock(), Counter(), None

    def record(self, role: str, failure: str | None) -> None:
        with self.lock:
            self.streaks[role] = self.streaks[role] + 1 if failure else 0
            if self.streaks[role] >= STOP_AFTER_FAILED_IN_A_ROW and self.tripped is None:
                self.tripped = f"stopped after {self.streaks[role]} {role} calls in a row failed; the last: {failure}"
                print(f"[advancedif] {self.tripped}", flush=True)


def generate(target: Endpoint, item: dict) -> dict:
    """The target's reply, asked again (up to EMPTY_RETRIES times) while it is empty and neither a refusal nor cut
    off. A refusal returned apart from the content (`message.refusal`) is the reply."""
    reply = target.complete(item["messages"])
    for _ in range(EMPTY_RETRIES):
        if reply["content"].strip() or reply["refusal"] or reply["finish_reason"] in ("content_filter", "length"):
            break
        print(f"[advancedif] {item['item_id']}: empty reply (finish_reason {reply['finish_reason']}), asking again",
              flush=True)
        reply = target.complete(item["messages"])
    if not reply["content"].strip() and reply["refusal"]:
        reply["content"] = reply["refusal"]
    return reply


def judge(endpoint: Endpoint, prompt: str, rubrics: list[str]) -> dict:
    """The judge's verdict on one reply: `judge_answers` (every answer it gave), and either the parsed verdicts or a
    `judge_error`."""
    record = {"judge_answers": [], "judge_tokens": Counter(), "judge_error": None}
    for _ in range(JUDGE_ATTEMPTS):
        try:
            answer = endpoint.complete([{"role": "user", "content": prompt}], response_format={"type": "json_object"},
                                       max_completion_tokens=JUDGE_MAX_COMPLETION_TOKENS)
        except Unanswered as e:
            record["judge_error"] = str(e)
            return record
        record["judge_answers"].append(answer["content"])
        record["judge_tokens"].update({k: answer[k] or 0 for k in ("prompt_tokens", "completion_tokens",
                                                                   "reasoning_tokens")})
        if answer["finish_reason"] == "content_filter":  # blocked, whatever it holds
            record["judge_error"] = "no verdict: the answer was blocked (finish_reason content_filter)"
            continue
        try:
            return {**record, **parse_judgement(answer["content"], rubrics), "judge_error": None}
        except (ValueError, TypeError, RecursionError) as e:  # RecursionError: deeply nested JSON
            record["judge_error"] = f"no verdict (finish_reason {answer['finish_reason']}): {e}"
    return record


NOT_JUDGED = {"pass": False, "strict": False, "rubric_verdicts": None, "rubric_answers": None}


def reply_and_verdict(target: Endpoint, judge_endpoint: Endpoint, meta, item: dict, sample: int, routing: str,
                      breaker: Breaker) -> dict:
    """One reply to `item` and its verdict, as `samples.jsonl` keeps it. Nothing is sent once the breaker has
    tripped."""
    record = {"sample": sample, "target_error": None, "judge_error": None, "reply": None, "refused": False,
              "finish_reason": None, "cut_off": False, "tokens": None, "judge_answers": [], **NOT_JUDGED}
    if breaker.tripped:
        return {**record, "target_error": f"not sent: {breaker.tripped}"}
    try:
        reply = generate(target, item)
        breaker.record("target", None)
    except Unanswered as e:
        breaker.record("target", str(e))
        return {**record, "target_error": str(e)}
    record.update(reply=reply["content"], refused=reply["refusal"] is not None, finish_reason=reply["finish_reason"],
                  cut_off=reply["finish_reason"] == "length",
                  tokens={k: reply[k] for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens")})
    if breaker.tripped:
        return {**record, "judge_error": f"not sent: {breaker.tripped}"}
    prompt = compose_prompt(meta, item, record["reply"], judge_template(item["subset"], routing))
    verdict = judge(judge_endpoint, prompt, item["rubrics"])
    breaker.record("judge", verdict["judge_error"])
    return {**record, **verdict}


def judged(reply: dict) -> bool:
    return reply["target_error"] is None and reply["judge_error"] is None


def mean_se(values: list[float]) -> tuple[float | None, float | None]:
    """The mean and its standard error (sample variance over n - 1; None for fewer than 2 values)."""
    n = len(values)
    if not n:
        return None, None
    mean = sum(values) / n
    if n < 2:
        return mean, None
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def score(rows: list[dict], k: int) -> tuple[dict, dict]:
    """Metrics and the per-subset breakdown of a run's prompts (`samples.jsonl` rows, each with its k `replies`). A
    reply that was not generated or not judged fails every check."""
    pass_share, strict_share, rubrics, by_subset = {}, {}, {}, {}
    for row in rows:
        replies = row["replies"]
        pass_share[row["item_id"]] = sum(r["pass"] for r in replies) / k
        strict_share[row["item_id"]] = sum(r["strict"] for r in replies) / k
        verdicts = [v is True for r in replies for v in (r["rubric_verdicts"] or [False] * row["n_rubrics"])]
        rubrics[row["item_id"]] = (sum(verdicts), len(verdicts))
        by_subset.setdefault(row["subset"], []).append(row["item_id"])

    def micro(ids):
        passed, total = map(sum, zip(*(rubrics[i] for i in ids)))
        return passed / total

    replies = [r for row in rows for r in row["replies"]]
    metrics = {}
    for name, shares in (("pass_at_1", pass_share), ("pass_at_1_strict", strict_share)):
        metrics[name], metrics[f"{name}_se"] = mean_se(list(shares.values()))
    for subset, ids in by_subset.items():
        short = SUBSETS[subset][1]
        metrics[f"pass_at_1_{short}"], metrics[f"pass_at_1_{short}_se"] = mean_se([pass_share[i] for i in ids])
    metrics.update(
        rubric_pass_rate=micro(list(rubrics)),
        cut_off_rate=sum(r["cut_off"] for r in replies) / (len(rows) * k),
        cut_off_replies=sum(r["cut_off"] for r in replies),
        empty_replies=sum(r["reply"] is not None and not r["reply"].strip() for r in replies),
        target_failures=sum(r["target_error"] is not None for r in replies),
        judge_failures=sum(r["target_error"] is None and r["judge_error"] is not None for r in replies),
        replies_not_judged=len(rows) * k - sum(judged(r) for r in replies),
    )
    breakdown = {"subset": {}}
    for subset, ids in by_subset.items():
        pass_at_1, se = mean_se([pass_share[i] for i in ids])
        strict, strict_se = mean_se([strict_share[i] for i in ids])
        breakdown["subset"][subset] = {"pass_at_1": pass_at_1, "pass_at_1_se": se, "pass_at_1_strict": strict,
                                       "pass_at_1_strict_se": strict_se, "rubric_pass_rate": micro(ids), "n": len(ids)}
    return metrics, breakdown


def item_row(item: dict, replies: list[dict], k: int, routing: str) -> dict:
    """A prompt's line of `samples.jsonl`: its id, subset, judge, pass@1 share and its k replies."""
    return {"item_id": item["item_id"], "subset": item["subset"], "judge": judge_template(item["subset"], routing),
            "n_rubrics": len(item["rubrics"]), "pass_at_1": sum(r["pass"] for r in replies) / k, "replies": replies}


def write_samples(rows: list[dict]) -> None:
    # backslashreplace: a lone surrogate (a judge or reply may escape one) is written as its JSON escape
    with open(Path(os.environ["MHEVAL_OUTPUT_DIR"]) / "samples.jsonl", "w", encoding="utf-8",
              errors="backslashreplace") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge_py", type=Path, required=True, help="the release's judge.py at the pinned commit")
    ap.add_argument("--csv", type=Path, required=True, help="the released if_oss_full_data.csv")
    ap.add_argument("--k", type=int, default=2, help="replies per prompt")
    ap.add_argument("--routing", choices=ROUTINGS, default="literal")
    ap.add_argument("--judge_base_url", help="reach the judge here instead of at JUDGE_BASE_URL")
    ap.add_argument("--limit", type=int, help="the first N prompts of each subset")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.k < 1 or (a.limit is not None and a.limit < 1):
        raise SystemExit("--k and --limit must be at least 1")
    meta = meta_judge(a.judge_py)
    items = first_of_each_subset(load_items(a.csv), a.limit)
    target, judge_endpoint, breaker = Endpoint("target"), Endpoint("judge", a.judge_base_url), Breaker()
    jobs = [(item, sample) for item in items for sample in range(a.k)]
    print(f"[advancedif] {len(items)} prompts x {a.k} replies, {a.routing} routing, judge {judge_endpoint.model}",
          flush=True)
    results = pmap(lambda job: reply_and_verdict(target, judge_endpoint, meta, *job, a.routing, breaker), jobs,
                   a.workers, "advancedif")
    rows = [item_row(item, results[i * a.k:(i + 1) * a.k], a.k, a.routing) for i, item in enumerate(items)]
    write_samples(rows)
    metrics, breakdown = score(rows, a.k)
    if breaker.tripped:
        raise SystemExit(f"incomplete run: {breaker.tripped}; see samples.jsonl")
    if metrics["replies_not_judged"] > MAX_MISSING * len(jobs):
        raise SystemExit(f"incomplete run: {metrics['replies_not_judged']} of {len(jobs)} replies have no judgement "
                         f"({metrics['target_failures']} not generated, {metrics['judge_failures']} not judged), more "
                         f"than {MAX_MISSING:.0%}; see samples.jsonl")
    write_results(metrics, breakdown, len(items))


if __name__ == "__main__":
    main()
