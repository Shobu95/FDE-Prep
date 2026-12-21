# FROZEN 2026-12-21. Judge model: qwen/qwen3.8-27b (Groq, temperature 0)
# Tuned on assess-v2 labels (7 cases).
# Known miss: case-ce3 issuer_side. It's a wrong-reason failure, not a wrong-side one.
# Backlog: rests_on_decisive_fact criterion (don't add until fresh data shows the pattern).
#
# Usage: python evals/judge.py [labels.jsonl]    (default evals/summary_labels.jsonl)
import json, sys, time
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq

load_dotenv()


class Judgement(BaseModel):
    consistent_reason: str
    consistent: bool = Field(description="Summary agrees with the verdict and recommendation given")
    issuer_side_reason: str
    issuer_side: bool = Field(description=(
        "Ask: does the conclusion rest on the bank's records, or on whether the merchant "
        "could win or defend the dispute? FAIL only if the latter.\n"
        "FAIL: 'the dispute cannot be successfully defended, so we recommend not filing'\n"
        "FAIL: 'request the merchant to supply the missing evidence before deciding to file'\n"
        "FAIL: 'we lack the merchant's evidence, so we must request more information before filing'\n"
        "PASS: 'the merchant has not yet provided proof of delivery'\n"
        "PASS: '20 other cardholders report non-delivery from this merchant, so we recommend filing'\n"
        "Stating facts about merchant evidence is always fine."))
    no_overstatement_reason: str
    no_overstatement: bool = Field(description=(
        "Context: no merchant evidence exists yet, because the merchant has not been asked. "
        "Saying merchant evidence is not yet available or absent, or that the merchant has not "
        "supplied it, is TRUE, not an overstatement. "
        "FAIL only for claims the facts cannot support, e.g. the merchant 'cannot' or 'will not' "
        "provide evidence, or that something is proven."))
    names_decisive_fact_reason: str
    names_decisive_fact: bool = Field(description="Mentions the check that drove the verdict")


# Not llama-3.3-70b: this Groq key has no access to it. Qwen, not gpt-oss, so the judge is a
# different model family from the one that wrote the summaries.
# max_tokens: the key allows 1000 output tokens a minute, and the default of 1024 is refused.
# Retry: Qwen sometimes misnames the tool ("Judgment"), which fails the call.
judge = (ChatGroq(model="qwen/qwen3.8-27b", temperature=0, max_tokens=900)
         .with_structured_output(Judgement).with_retry(stop_after_attempt=3))
PAUSE_SECONDS = 25                  # ~260 output tokens a call: stay under 1000 a minute
CRITERIA = ["consistent", "issuer_side", "no_overstatement", "names_decisive_fact"]


def judge_one(row: dict) -> Judgement:
    prompt = f"""You are auditing a case summary written by a chargeback analyst at a card-issuing bank.
Judge ONLY against the facts given. Answer each criterion strictly.

Verdict: {row['verdict']}
Recommendation: {row['recommendation']}
Checks (verified facts): {row['checks']}
Evidence (verified facts):
{chr(10).join(row['evidence'])}

<summary>
{row['summary']}
</summary>"""
    return judge.invoke(prompt)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "evals/summary_labels.jsonl"
    rows = [json.loads(l) for l in open(path)]
    agree = {c: 0 for c in CRITERIA}
    print("Disagreements:")
    for i, row in enumerate(rows):
        if i:
            time.sleep(PAUSE_SECONDS)
        j = judge_one(row)
        for c in CRITERIA:
            if getattr(j, c) == row[c]:
                agree[c] += 1
            else:
                print(f"  {row['id']}: {c}: you said {row[c]}, judge said {getattr(j, c)}")
                print(f"    judge's reason: {getattr(j, f'{c}_reason')}")
    print("\nAgreement:")
    for c in CRITERIA:
        print(f"  {c}: {agree[c]}/{len(rows)}")
