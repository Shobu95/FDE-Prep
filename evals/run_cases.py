import json, os, sys, time
from dotenv import load_dotenv
from langfuse import get_client, Evaluation
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()
from disputes.graph import build_graph
from disputes.service import submit_dispute

langfuse = get_client()
graph = build_graph().compile(checkpointer=InMemorySaver())
NOW = "2026-11-01T00:00:00+00:00"
PAUSE_SECONDS = 60

with open("evals/cases.jsonl") as f:
    cases = [json.loads(line) for line in f]

# CASES=case-ce3,case-refunded runs only those (e.g. to retry the ones a quota error crashed)
if os.environ.get("CASES"):
    wanted = set(os.environ["CASES"].split(","))
    unknown = wanted - {c["id"] for c in cases}
    if unknown:
        sys.exit(f"Unknown case id(s) in CASES: {', '.join(sorted(unknown))}")
    cases = [c for c in cases if c["id"] in wanted]

data = [{
    "input": {"complaint": c["complaint"], "transaction_id": c["transaction_id"], "case_id": c["id"]},
    "expected_output": {
        "reason_code": c["expected_code"],
        "verdict": c["expected_verdict"],
        "allowed": c["allowed_recommendations"],
    },
} for c in cases]


def task(*, item, **kwargs):
    time.sleep(PAUSE_SECONDS)                        # stay under the per-minute token cap
    inp = item["input"]
    dispute_id = f"eval-{inp['case_id']}"
    state = submit_dispute(
        graph, inp["complaint"], inp["transaction_id"],
        # The callback puts the graph's nodes and tool calls inside this item's eval trace
        {"configurable": {"thread_id": dispute_id}, "callbacks": [CallbackHandler()]},
        dispute_id=dispute_id, received_at=NOW,
    )
    cf = state.get("case_file", {})
    return {
        "reason_code": state.get("reason_code"),
        # case_file is empty when the dispute went to manual_review (reason code OTHER)
        "verdict": cf.get("verdict"),
        "recommendation": cf.get("recommendation"),             # final, after policy
        "model_recommendation": cf.get("model_recommendation"),
        "decided_by": cf.get("decided_by"),
    }


def code_match(*, output, expected_output, **kwargs):
    want, got = expected_output["reason_code"], output["reason_code"]
    return Evaluation(name="code_match", value=int(got == want), comment=f"expected {want}, got {got}")


def verdict_match(*, output, expected_output, **kwargs):
    want, got = expected_output["verdict"], output["verdict"]
    return Evaluation(name="verdict_match", value=int(got == want), comment=f"expected {want}, got {got}")


def recommendation_ok(*, output, expected_output, **kwargs):
    allowed, got = expected_output["allowed"], output["recommendation"]
    return Evaluation(name="recommendation_ok", value=int(got in allowed),
                      comment=f"allowed {allowed}, got {got}")


def model_agrees(*, output, **kwargs):
    # Not pass/fail, just a measurement. Settled verdicts: did the model echo the decision it
    # was told? Unverified: the model isn't told, so this is whether its own pick matches
    # UNVERIFIED_POLICY. decided_by is "policy" on every new case file; older ones said
    # "model" for unverified, where the model's answer was final and always agreed.
    if output["decided_by"] != "policy":
        return []
    agrees = output["model_recommendation"] == output["recommendation"]
    return Evaluation(name="model_agrees", value=int(agrees),
                      comment=f"{output['decided_by']} set {output['recommendation']}, "
                              f"model said {output['model_recommendation']}")


SCORES = ["code_match", "verdict_match", "recommendation_ok", "model_agrees"]


def summary(*, item_results, **kwargs):
    """Run-level mean of each item score. Items whose task raised never get here (they are
    reported after the run), so the comment says how many items each mean covers."""
    evals = []
    for name in SCORES:
        values = [e.value for r in item_results for e in r.evaluations if e.name == name]
        mean = sum(values) / len(values) if values else 0
        evals.append(Evaluation(name=f"{name}_rate", value=mean,
                                comment=f"{sum(values)}/{len(values)} items"))
    return evals


result = langfuse.run_experiment(
    name="case-outcomes",
    run_name=sys.argv[1] if len(sys.argv) > 1 else "assess-v2",
    data=data,
    task=task,
    evaluators=[code_match, verdict_match, recommendation_ok, model_agrees],
    run_evaluators=[summary],
    max_concurrency=1,
)
print(result.format())

print("\nFailures:")
failed = 0
seen = set()
for r in result.item_results:
    item = r.item if isinstance(r.item, dict) else {"input": r.item.input, "expected_output": r.item.expected_output}
    case_id, want = item["input"]["case_id"], item["expected_output"]
    seen.add(case_id)
    scores = {e.name: e.value for e in r.evaluations}
    misses = [n for n in ("code_match", "verdict_match", "recommendation_ok") if scores.get(n) == 0]
    if misses:
        failed += 1
        out = r.output
        print(f"  {case_id}: failed {', '.join(misses)}")
        print(f"    code {out['reason_code']} (expected {want['reason_code']}), "
              f"verdict {out['verdict']} (expected {want['verdict']})")
        print(f"    recommendation {out['recommendation']} (allowed {want['allowed']}), "
              f"set by {out['decided_by']}, model said {out['model_recommendation']}")
# run_experiment drops items whose task raised (e.g. a 413 from Groq) and only logs them,
# so they never reach item_results or the rates above: report them here
for c in cases:
    if c["id"] not in seen:
        failed += 1
        print(f"  {c['id']}: no result, the task raised (see the error logged above)")
if not failed:
    print("  none")
langfuse.flush()

# Crashed items never reach item_results and run_experiment doesn't raise, so without this
# a run where every case crashed would still exit 0 and CI would report green
crashed = len(data) - len(result.item_results)
if crashed:
    print(f"\n{crashed} case(s) crashed")
    sys.exit(1)