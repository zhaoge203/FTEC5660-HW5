# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

### Task 2: Loop design

```mermaid
flowchart LR
    A[Initial instructions] --> B[Score on check and learn]
    B --> C[Sample up to 18 diverse mistakes<br/>and 6 correct learn examples]
    C --> D[Creative LLM rewrites<br/>the complete instructions]
    D --> E[Score candidate on check]
    E --> F{Improvement exceeds<br/>the keep margin?}
    F -- Yes --> G[Retain candidate and<br/>re-score it on learn]
    F -- No --> H{Second attempt<br/>available?}
    H -- Yes --> D
    H -- No --> I[Keep incumbent]
    G --> J{Stop condition or<br/>round limit reached?}
    I --> J
    J -- No --> C
    J -- Yes --> K[Answer test with<br/>best retained instructions]
```

The analyst makes exactly one model call per question. It returns both an
arithmetic formula and a numeric answer; `answer()` evaluates a valid formula
with the provided `calc()` and uses the number only as a fallback. The loop
first scores the initial instructions on `check` and `learn`. Each round then
samples up to 18 wrong learn examples round-robin across all six question
kinds, plus up to six correct examples that show behaviour worth preserving.
The optimizer must infer general conventions, avoid company- or ID-specific
rules, preserve successful behaviour, and prohibit early or coarse rounding.
A candidate is retained only when its check score beats the incumbent by more
than 1 point below 90%, or by more than 0.5 point at 90% and above. A rejected
candidate can receive one feedback-aware second attempt. The incumbent is
re-scored on learn only after a kept rewrite. The loop stops when learn is
solved and check is at least 99%, after two unproductive rounds under the
conditions in the code, at five rounds, or before the 1,450-call working budget
(50 calls below the hard limit). `history.csv` records both the candidate score
and the best retained score for every attempted round.

### Task 2: Measured results

> **Run status:** the implementation has passed offline tests, but no
> DeepSeek API key is configured in this workspace. The following measured
> fields are intentionally pending; no scores or learned rules have been
> invented. Complete them from one real public-desk run before submission.

```bash
python hw5.py --desk public_desk
python make_report_assets.py
```

| Measurement | Result |
| --- | --- |
| Initial check score | **Pending real run** |
| Best retained check score | **Pending real run** |
| Final test score | **Pending real run** |
| Model calls used by `improve()` | **Pending real run** |

After the run, `make_report_assets.py` creates the required chart from
`history.csv` and prints the test score from `results.csv`:

![Check score per optimization round](check_scores.svg)

### Task 2: Analysis of the learned instructions

**Pending real run.** Paste the final `best_instructions.txt` here and discuss
which general conventions the loop inferred for change, growth, share,
“by how much,” average, and ratio questions. Compare those rules with the
correct answers rather than assuming every learned rule is right. Explicitly
inspect formulas, signs, denominators, averaging, and any rounding language.

### Task 2: One remaining mistake

**Pending real run.** Select one row with `correct = 0` from `results.csv`,
show its question, model answer, and desk answer, and explain the likely cause
using its report in `public_desk/test.json`. Distinguish a wrong learned
convention from table extraction, arithmetic, or answer-format failure.

### Offline validation

The repository includes seven offline tests covering exact calculator use,
numeric fallback, instruction cleanup, six-kind mistake sampling, kept and
rejected rewrites, early stopping, and call counting:

```bash
python -m unittest -v test_hw5.py
```

### Task 3: Reflection — guidelines for human–AI collaboration

An ideal human–AI partnership is complementary rather than substitutive. The
human should define purposes, constraints, and standards of accountability;
the AI should extend the human’s ability to search, calculate, generate, and
compare. I should delegate tasks, not responsibility. This is particularly
important in finance, where a fluent answer can still contain a wrong sign, an
unsuitable denominator, or an unsupported assumption. Every consequential AI
output therefore needs an appropriate verification path: check the source,
recompute the result, compare an alternative, or ask a qualified person.

Reliance should be calibrated by risk and reversibility. For low-risk drafting,
rapid iteration with AI is useful. For high-stakes decisions, the human should
slow down, inspect evidence, and retain an independent baseline. I should also
make a serious first attempt before requesting a solution, then use the AI
response as feedback rather than as a substitute for thinking. Asking for
counterarguments, explaining the answer in my own words, and solving a similar
problem without assistance help turn AI use into deliberate practice. These
habits protect judgment, creativity, and intellectual independence.

AI should expand agency rather than quietly narrow it. Systems should make
their uncertainty and limitations visible, preserve meaningful human choices,
and support inspection and correction. I should be transparent about material
AI assistance and avoid using AI to manufacture false authority. Privacy,
fairness, and the interests of people affected by an output are part of the
task, not optional checks after it. Nor should efficiency be the only measure
of success: a good collaboration leaves the human more capable, informed, and
free to act than before.

Building agents can also improve the builder. A useful agent forces me to make
goals explicit, decompose vague problems, design feedback, and confront errors
without hiding behind confident language. Keep-if-better evaluation teaches a
broader personal lesson: revise beliefs using evidence, not attachment to the
first answer. At the same time, automation should not remove empathy or moral
judgment. The best partnership combines computational scale with human
humility, curiosity, responsibility, and care. My practical rule is therefore:
**use AI to widen the space of possibilities, use evidence to narrow it, and
keep human values and accountability in charge of the final choice.**
