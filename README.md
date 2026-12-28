# Dispute agent

An AI agent that investigates card disputes. It reads the cardholder's complaint, looks up Visa's rules, checks the bank's records and recommends what to do. A person makes the decision.

**[Try the live demo](https://agent.purplemoss-5fc6431b.uaenorth.azurecontainerapps.io)**: pick a case, watch it run, then review it yourself. No sign-up needed.

Everything here uses synthetic data, and nothing is sent to Visa.

## The problem

When a cardholder says "I never made this purchase", someone at the bank has to work out which Visa rule applies, pull the transaction and its history, and judge whether the claim holds up. Filing a bad dispute costs money. Missing a good one costs the customer.

The agent does the investigation and shows its evidence. It covers four Visa reason codes: 10.4 (card-absent fraud), 12.6 (duplicate or paid by other means), 13.1 (not received) and 13.3 (not as described or defective). Anything else goes to a person.

## How it works

![Animated diagram: a complaint goes through eight steps, from removing card numbers to recording each review](docs/how-it-works.svg)

Complaints outside the four codes skip to manual triage. If two reviewers disagree, the case is escalated.

The model reads and writes. Code decides.

| Done by the model | Done by code |
|---|---|
| Work out which kind of dispute it is | Compare the claim with the bank's records |
| Pick out what the rules require | Set the verdict and the recommendation |
| Summarize the case | Check that every citation points to a rule the model was given |

## Results

| Measure | Result |
|---|---|
| Classification accuracy, 46 labelled complaints, 3 runs | **98.55%** mean (97.83%, 100%, 97.83%) |
| End-to-end cases with a known right answer | **7 of 7** |
| Automated tests | **217** |
| Agent image after moving the rules search to build time | 2.74 GB → **458 MB** |

Every pull request runs the tests, then the classification eval. The build fails if accuracy drops below its threshold, or if any item goes unscored.

## Deployment

| Part | Runs on |
|---|---|
| Agent API and demo page | Azure Container Apps, public |
| Bank MCP server | Azure Container Apps, no public address |
| Case state and audit log | Azure Database for PostgreSQL |
| Secrets | Azure Key Vault, read through a managed identity |
| Models | Groq, with OpenRouter as the backup |
| Traces and evals | Langfuse |

## Design decisions

- **Disputes of $500 or more need two reviewers.** The second reviewer isn't shown the first decision. Both are collected before anything happens, because closing on the first rejection would reveal it.
- **The app can't rewrite its audit log.** Its database role can only add and read audit rows, and triggers block changes as a second barrier.
- **Missing evidence is not the same as no evidence.** If the bank can't be reached, the case is marked as unreadable, not as unsupported.
- **The agent stores no password for the bank.** In Azure it proves who it is with a managed identity. The bank checks each token's signature, issuer, audience, expiry and role.
- **Card numbers are removed before anything is saved or sent to a model.**
- **The public demo can't reach real disputes.** Visitors choose from fixed cases, within hourly and daily limits.

## What I'd change for production

- Run disputes from a queue, so a restart can't stall one halfway
- Put Postgres on a private network
- Lock reviews in the database, so the agent can run as more than one copy
- Sign supervisors in through Entra ID instead of API keys
- Define the infrastructure in Bicep

## Run it locally

You need Python 3.12, Docker, a Groq key, an OpenRouter key and two Entra ID app registrations (one for the agent, one for the bank).

```bash
cp .env.example .env                  # then fill it in

python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .
python ingestion/ingest.py            # builds rules_index.json from data/visa_dispute_guidelines.pdf

docker compose up --build             # http://localhost:8080
```

Run the tests, which need no keys:

```bash
pip install -r requirements-eval.txt pytest
python -m pytest tests -q
```

Tests that need `rules_index.json` are skipped if you haven't built it.

## Where things are

| Path | What's in it |
|---|---|
| `disputes/` | The agent: graph, rules, checks, review, API and demo |
| `bank/` | The mock bank, an MCP server with four read-only tools |
| `ingestion/` | Turns Visa's PDF into the rules index |
| `evals/` | Labelled datasets, the CI gate and the end-to-end cases |
| `scripts/` | Database setup, and `azure.sh` to start, stop and deploy |

The `tutorial` branch is the version I built step by step. `main` is the same system, reorganized.

## Built by

Shoaib Ahmed · [LinkedIn](https://www.linkedin.com/in/shoaib95/)