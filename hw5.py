#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. Answer questions about "
    "company annual reports using only the supplied table and notes. Identify "
    "the requested rows, columns, periods, and units before calculating. Learn "
    "and apply the desk's general conventions from the instructions; never "
    "special-case a company or question ID. Show precise numeric answers and "
    "do not introduce rounding rules."
)

# The reply format is added after the instructions on every call.  The formula
# lets answer() use the provided safe calculator instead of trusting mental
# arithmetic; the numeric field remains a fallback for an invalid formula.
ANSWER_FORMAT = """
Reply with JSON only: {"formula": "<arithmetic expression>", "answer": <a number>}
The formula must contain only numeric literals, parentheses, + - * / **, and
must calculate the requested answer from values in the report. Do not use round().
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer one question, using PAL when the model supplies a valid formula."""
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    data = parse_json(reply)
    formula = data.get("formula")
    if isinstance(formula, str) and formula.strip():
        calculated = calc(formula)
        if calculated is not None:
            return calculated
    return to_float(data.get("answer"))


def _question_kind(question: str) -> str:
    """Broad, desk-independent groups used only to diversify feedback."""
    text = question.lower()
    for token, kind in (("average", "average"), ("ratio", "ratio"),
                        ("share", "share"), ("by how much", "by_how_much"),
                        ("growth", "growth"), ("change", "change")):
        if token in text:
            return kind
    return "other"


def _stratified_rows(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Select a reproducible mixture of question kinds, not one dominant kind."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(_question_kind(row["question"]), []).append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected: list[dict] = []
    kinds = sorted(groups)
    while len(selected) < limit and any(groups.values()):
        for kind in kinds:
            if groups[kind] and len(selected) < limit:
                selected.append(groups[kind].pop())
    return selected


def _clean_instructions(text: str) -> str:
    """Accept plain text (or an optional JSON wrapper), not markdown fences."""
    text = text.strip()
    parsed = parse_json(text)
    if isinstance(parsed.get("instructions"), str):
        text = parsed["instructions"].strip()
    fenced = re.fullmatch(r"```(?:text|markdown)?\s*(.*?)\s*```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    text = re.sub(r"^(?:revised |new )?instructions\s*:\s*", "", text,
                  flags=re.I).strip()
    return text


def _optimizer_prompt(instructions: str, learn_score: float,
                      wrong: list[dict], correct: list[dict], round_no: int,
                      attempt: int, best_check: float,
                      rejected: list[tuple[str, float]]) -> str:
    """Build feedback-rich but desk-agnostic reflection prompt."""
    sections = [
        "Revise an LLM equity analyst's instructions so it learns an unwritten "
        "house style from corrected examples. The same six question wordings occur "
        "on other companies and on a held-out desk, so infer GENERAL calculation "
        "conventions rather than memorising examples.",
        f"Round {round_no}, attempt {attempt}. Current learn accuracy: "
        f"{learn_score:.1f}%. Current check accuracy: {best_check:.1f}%.",
        "CURRENT INSTRUCTIONS:\n" + instructions,
        "WRONG LEARN EXAMPLES (table, question, analyst answer, desk answer):\n"
        + "\n\n".join(mistake_text(row) for row in wrong),
    ]
    if correct:
        sections.append(
            "ALREADY-CORRECT EXAMPLES (preserve their successful behaviour):\n"
            + "\n\n".join(mistake_text(row) for row in correct))
    if rejected:
        feedback = []
        for old_instructions, old_score in rejected[-2:]:
            feedback.append(f"Check score {old_score:.1f}%:\n{old_instructions}")
        sections.append("REJECTED REWRITES THIS ROUND; do not repeat their "
                        "unsuccessful changes:\n" + "\n\n".join(feedback))
    sections.append(
        "Compare the table values, analyst answers, and desk answers. Infer rules "
        "for each question kind: amount versus percentage, total versus per-period "
        "average, sign and direction, denominator, ratio scaling, and treatment of "
        "missing or negative values. Use the correct examples to avoid breaking "
        "rules that already work. If evidence is ambiguous, keep the current rule "
        "rather than guessing. Never include company names, row-specific constants, "
        "question IDs, or lookup answers. Do not round intermediate calculations or "
        "require fewer than four final decimals. Return ONLY the complete revised "
        "instructions as plain text, with no commentary, JSON, or code fences.")
    return "\n\n".join(sections)


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Reflect on diverse learn errors, validate rewrites, and hill-climb."""
    history: list[dict] = []
    best = INITIAL_INSTRUCTIONS
    rounds = min(max(0, max_rounds), MAX_ROUNDS)
    # answer() uses one call per item; reserve 50 calls rather than touching the
    # hard 1,500-call cutoff. Both models share the same counter.
    budget = MAX_CALLS - 50
    if rounds == 0 or llm.calls() + len(check) > budget:
        return best, history

    best_check, _ = score(llm, best, check)
    learn_score, learn_rows = score(llm, best, learn)
    no_keep_streak = 0

    for round_no in range(1, rounds + 1):
        wrong = [row for row in learn_rows if row["correct"] == 0]
        correct = [row for row in learn_rows if row["correct"] == 1]
        if not wrong and best_check >= 99.0:
            break

        examples = _stratified_rows(wrong, min(18, len(wrong)), round_no)
        good_examples = _stratified_rows(correct, min(6, len(correct)),
                                         100 + round_no)
        rejected: list[tuple[str, float]] = []
        candidates: list[tuple[str, float, bool]] = []

        for attempt in range(1, 3):
            if llm.calls() + 1 + len(check) > budget:
                break
            prompt = _optimizer_prompt(best, learn_score, examples, good_examples,
                                       round_no, attempt, best_check, rejected)
            new = _clean_instructions(ask(
                llm_creative,
                "You optimize instruction-following analysts through careful, "
                "evidence-based reflection. Return only revised instructions.",
                prompt))
            if len(new) < 40 or len(new) > 20000 or new == best:
                rejected.append((new or "(empty reply)", float("-inf")))
                continue
            new_check, _ = score(llm, new, check)
            # Early rewrites must gain at least two questions; near convergence,
            # a one-question gain is accepted. Equal or worse scores are rejected.
            margin = 0.5 if best_check >= 90.0 else 1.0
            kept = new_check > best_check + margin
            candidates.append((new, new_check, kept))
            if kept:
                best = new
                best_check = new_check
                break
            rejected.append((new, new_check))
            # A second sample is useful only when there is room for it and for
            # the next learn evaluation if it is accepted.
            if (attempt == 1 and
                    llm.calls() + 1 + len(check) + len(learn) > budget):
                break

        if not candidates:
            break
        # One history row per round, recording the best candidate even if the
        # incumbent was retained. Additional fields make the run auditable.
        representative = max(candidates, key=lambda entry: entry[1])
        new, new_check, kept = representative
        if any(entry[2] for entry in candidates):
            representative = next(entry for entry in candidates if entry[2])
            new, new_check, kept = representative
        history.append({"round": round_no, "check_score": new_check,
                        "best_check_score": best_check, "kept": kept,
                        "attempts": len(candidates), "learn_score": learn_score,
                        "instructions": new})

        if kept:
            no_keep_streak = 0
            if round_no < rounds:
                if llm.calls() + len(learn) > budget:
                    break
                learn_score, learn_rows = score(llm, best, learn)
        else:
            no_keep_streak += 1
            if no_keep_streak >= 2 and (round_no >= 3 or best_check >= 95.0):
                break

    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
