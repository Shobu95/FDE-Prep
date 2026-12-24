import sys
from dotenv import load_dotenv
from langfuse import get_client, Evaluation

if len(sys.argv) != 2:
    sys.exit("usage: python evals/run_eval.py <dataset-name>")
DATASET = sys.argv[1]

load_dotenv()
sys.path.insert(0, ".")          # so we can import main.py from the project root
from main import classify
from redact import redact
from collections import defaultdict
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.runnables import RunnableLambda
from langfuse.langchain import CallbackHandler

classify_runnable = RunnableLambda(classify)

import os

RUNS = int(os.environ.get("EVAL_RUNS", "3"))
RUN_NAME = os.environ.get("RUN_NAME") or (
    f"ci-{os.environ['GITHUB_SHA'][:7]}" if "GITHUB_SHA" in os.environ else "local")
# Optional, comma-separated item ids to leave out, e.g. to fit a provider's daily request
# cap. A run with skipped items is partial: it's labelled so, and it isn't the full gate
SKIP = {s for s in os.environ.get("EVAL_SKIP", "").split(",") if s}

# Minimum acceptable value for each run-level score (names match run_metrics).
THRESHOLDS = {
    "accuracy": 0.93,
    "precision_10.4": 0.85,
}

passes = defaultdict(int)
totals = []
short_runs = []      # (run, scored, expected) for runs that lost items to errors
langfuse = get_client()
dataset = langfuse.get_dataset(DATASET)
if SKIP:
    unknown = SKIP - {i.id for i in dataset.items}
    if unknown:
        sys.exit(f"EVAL_SKIP names items not in {DATASET}: {sorted(unknown)}")
    dataset.items[:] = [i for i in dataset.items if i.id not in SKIP]
    print(f"PARTIAL RUN: {len(dataset.items)} items, skipping {sorted(SKIP)}")


def task(*, item, **kwargs):
    # Running classify as a runnable passes this config down to the
    # LLM call inside it (invoke_with_fallback), so the LLM call shows up under
    # this item's experiment trace. The usage handler tallies the tokens
    # of every LLM call made during this item.
    usage = UsageMetadataCallbackHandler()
    patch = classify_runnable.invoke(
        # classify is called directly, not through submit_dispute, so redact here: otherwise
        # the complaint reaches the Groq prompt and the trace unredacted
        {"raw_complaint": redact(item.input["complaint"])},
        config={"callbacks": [CallbackHandler(), usage]},
    )
    calls = usage.usage_metadata.values()     # one entry per model name
    return {
        "reason_code": patch["reason_code"],
        "confidence": patch["confidence"],
        "rationale": patch["rationale"],
        "input_tokens": sum(u["input_tokens"] for u in calls),
        "output_tokens": sum(u["output_tokens"] for u in calls),
        "total_tokens": sum(u["total_tokens"] for u in calls),
    }


def exact_match(*, output, expected_output, **kwargs):
    expected = expected_output["reason_code"]
    got = output["reason_code"]
    return Evaluation(
        name="exact_match",
        value=1 if got == expected else 0,
        comment=f"expected {expected}, got {got}",
    )


def token_count(*, output, **kwargs):
    return Evaluation(
        name="total_tokens",
        value=output["total_tokens"],
        comment=f"{output['input_tokens']} in / {output['output_tokens']} out",
    )


PRECISION_CODES = ["10.4", "12.6", "13.1", "13.3"]


def run_metrics(*, item_results, **kwargs):
    evals = []

    scores = [e.value for r in item_results for e in r.evaluations if e.name == "exact_match"]
    if scores:
        evals.append(Evaluation(
            name="accuracy",
            value=sum(scores) / len(scores),
            comment=f"{sum(scores)}/{len(scores)} correct",
        ))
    else:
        evals.append(Evaluation(name="accuracy", value=0, comment="no scored items"))

    for code in PRECISION_CODES:
        predicted = correct = 0
        for r in item_results:
            got = r.output["reason_code"] if r.output else None
            if got == code:
                predicted += 1
                correct += int(r.item.expected_output["reason_code"] == code)
        if predicted == 0:
            continue    # precision undefined: skip rather than log a misleading 0
        evals.append(Evaluation(
            name=f"precision_{code}",
            value=correct / predicted,
            comment=f"{correct}/{predicted} predicted {code} were correct",
        ))

    tokens = [r.output["total_tokens"] for r in item_results if r.output]
    if tokens:
        evals.append(Evaluation(
            name="total_tokens_run",
            value=sum(tokens),
            comment=f"{len(tokens)} items, avg {sum(tokens) / len(tokens):.0f}/item",
        ))

    return evals


CODES = ["10.4", "12.6", "13.1", "13.3", "OTHER"]
matrix = {e: {g: 0 for g in CODES} for e in CODES}


def print_matrix(matrix):
    print("\nexpected ↓ / got →  " + "".join(f"{c:>7}" for c in CODES))
    for e in CODES:
        print(f"{e:<19}" + "".join(f"{matrix[e][g]:>7}" for g in CODES))

    print("\ncode    precision  recall")
    for c in CODES:
        tp = matrix[c][c]
        predicted = sum(matrix[e][c] for e in CODES)   # column c
        actual = sum(matrix[c].values())               # row c
        precision = f"{tp / predicted:.2f}" if predicted else "n/a"
        recall = f"{tp / actual:.2f}" if actual else "n/a"
        print(f"{c:<8}{precision:>9}{recall:>8}")


for i in range(1, RUNS + 1):
    result = dataset.run_experiment(
        name="classifier",
        run_name=f"{RUN_NAME}-{i}",
        task=task,
        evaluators=[exact_match, token_count],
        run_evaluators=[run_metrics],
        max_concurrency=2,
    )
    print(result.format())

    print(f"\nFAILURES (run {i})")
    correct = 0
    for r in result.item_results:
        expected = r.item.expected_output["reason_code"]
        got = r.output["reason_code"] if r.output else None
        passes[r.item.id] += int(got == expected)   # += 0 still registers the id
        correct += int(got == expected)
        if got not in CODES:
            print(f"{r.item.id}: unexpected output {got!r}, left out of matrix")
            continue
        matrix[expected][got] += 1

        if got != expected:
            print(f"{r.item.id}: expected {expected}, got {got}")
            print(f"   {r.output['rationale']}")

    # run_experiment drops items whose task raised: say how many were actually scored
    print(f"scored {len(result.item_results)} of {len(dataset.items)} items")
    if len(result.item_results) < len(dataset.items):
        short_runs.append((i, len(result.item_results), len(dataset.items)))
    totals.append(correct / len(result.item_results) if result.item_results else 0)

print("\nACCURACY PER RUN")
for i, acc in enumerate(totals, 1):
    print(f"run {i}: {acc:.2%}")
print(f"mean:  {sum(totals) / len(totals):.2%}")

print(f"\nPASSES PER ITEM (out of {RUNS})")
for item_id, n in sorted(passes.items(), key=lambda kv: (kv[1], kv[0])):
    tag = "always fails" if n == 0 else "flaky" if n < RUNS else ""
    print(f"{item_id:<24}{n}/{RUNS}  {tag}")

print_matrix(matrix)
langfuse.flush()    # send traces before a possible non-zero exit


# Exit 2, not 1: the gate didn't fail, it couldn't be measured. Items whose task raised
# (with NO_FALLBACK, a primary outage or quota) are missing, so the scores describe a
# different set than the gate is for. Checked before the gate so it can't print PASSED
if short_runs:
    print("\nINFRASTRUCTURE FAILURE: items errored, so the gate wasn't measured")
    for run, scored, expected in short_runs:
        print(f"  run {run}: scored {scored} of {expected} items")
    print("  (each failed item's error is printed above, as 'Item N failed: ...')")
    sys.exit(2)


def pooled_precision(code):
    """Precision for one code over all runs, from the confusion matrix."""
    predicted = sum(matrix[e][code] for e in CODES)    # column total
    return matrix[code][code] / predicted if predicted else None


measured = {"accuracy": sum(totals) / len(totals) if totals else None}
for name in THRESHOLDS:
    if name.startswith("precision_"):
        measured[name] = pooled_precision(name.removeprefix("precision_"))

failures = []
for name, limit in THRESHOLDS.items():
    value = measured.get(name)
    if value is None:
        failures.append(f"{name}: not measured (no predictions) < {limit}")
    elif value < limit:
        failures.append(f"{name}: {value:.2f} < {limit}")

if failures:
    print("\nGATE FAILED")
    for f in failures:
        print("  " + f)
    sys.exit(1)

print("\nGATE PASSED")