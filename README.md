<div align="center">

<img src="assets/cashpilot-mark.svg" alt="CashPilot logo" width="76" />

# CashPilot

### Model cash flow. Stress-test decisions. Understand liquidity risk.

A Python and Streamlit cash-flow forecasting workspace with deterministic projections, seeded Monte Carlo simulations, combined what-if scenarios, and a conversational analyst grounded in calculated results.

</div>

> **Project status:** Local portfolio project. It has not been publicly deployed. The optional AI Analyst calls Groq only after an adult user confirms age and consents.

## Product overview

CashPilot helps a business owner or finance professional explore how expected receipts, recurring expenses, customer payment uncertainty, and proposed business changes affect cash. It accepts forecast inputs by CSV or manual entry, preserves the underlying financial model, and separates deterministic projections from probabilistic simulation results.

The AI Analyst supports free-text questions and follow-ups. When a question needs a what-if calculation, Groq can call a single validated Python scenario function. The model does not edit source transactions. CashPilot presents calculated results separately from the model's explanation.

## Screenshots

Screenshots using fictional demo data will be added here. No real customer or financial data is included in the repository.

## Features

- CSV upload with column mapping, preview, and validation; manual transaction and customer entry.
- Editable starting cash, forecast horizon, payment uncertainty, one-time and recurring cash flows.
- Deterministic cash forecast, first shortage date, projected minimum and ending balances.
- 10,000 seeded Monte Carlo paths with percentile bands and a simulated minimum-cash distribution.
- Combined scenario analysis for customer or invoice delays, partial payments, added revenue, unexpected expenses, and individual or grouped hiring.
- AI Analyst free-text conversations, follow-up context, suggested questions, and locally executed scenario function calls.
- Age confirmation, consent, server-side usage caps, environment-based credentials, and sanitized developer error logs.

## Technology

| Area | Implementation |
| --- | --- |
| Interface | Streamlit, Altair, custom CSS and SVG assets |
| Financial model | Python, pandas, NumPy |
| AI provider | Groq Cloud Chat Completions API using the `groq` SDK |
| Default AI model | `openai/gpt-oss-120b` |
| Tests | Python `unittest`, Streamlit `AppTest` |

Groq documents local tool calling for GPT-OSS-120B. Its current Free Plan rate-limit table lists 10 requests/minute and 100/day for this model; exact limits can vary by account. CashPilot applies lower in-app limits. These are not a guarantee of service availability or a billing setting. The project does not activate paid billing.

## Financial model and Monte Carlo method

The deterministic forecast applies expected transaction dates and configured customer delays, then rolls cash balances forward across the selected horizon. Recurring expenses continue at their configured interval. A deterministic shortage occurs when a projected cash balance falls below zero.

Monte Carlo simulation samples customer payment delays using each customer's configured uncertainty and calculates cash paths from those sampled dates. CashPilot uses 10,000 trials for the primary dashboard, a reproducible seed, and shows daily 5th–95th percentile cash-balance bands. The minimum-cash distribution measures each trial's lowest projected balance during the horizon. Cash shortage probability is the share of trials whose minimum balance is below zero. The additional reserve for a 95% modeled coverage target is calculated from the 5th percentile of simulated minimum cash: the amount needed to bring that percentile to zero, floored at zero.

Scenario adjustments are applied as explicit deterministic assumptions before simulation. Monte Carlo uncertainty then varies eligible customer payment timing around the modified scenario. A scenario comparison reports deterministic and simulated results separately. This is a model, not a guarantee; input quality and assumptions affect the result.

## Groq AI Analyst

CashPilot sends the user's question, recent conversation, and compact relevant forecast context to Groq after the user confirms they are 18 or older and consents. Context may include cash, forecast duration, metrics, customer labels, invoice amounts and dates, and up to 20 expense descriptions for expense questions. Transaction descriptions are treated as untrusted data. Groq can request one scenario tool call; Python validates the assumptions and performs the calculation locally. The original records remain unchanged.

CashPilot is a financial modeling and educational decision-support application, not a professional financial advisory service. The system instruction directs the AI to explain user-specified modeled outcomes, distinguish calculation from interpretation, avoid authoritative professional recommendations, and leave decisions to users. Groq's Services Agreement says its AI Model Services should not be used for professional financial advice. Review the [AI notice](legal/financial-ai-disclaimer.md), [data flow and safeguards](docs/privacy-and-deployment.md), [privacy notice](legal/privacy.md), and [third-party services inventory](legal/third-party-services.md).

Groq says inference inputs and outputs are not retained by default but may be logged for reliability or abuse monitoring for up to 30 days. An organization administrator can configure Zero Data Retention; CashPilot cannot check the provider account setting. Do not submit sensitive, confidential, or personal information.

## Local setup

Requires Python 3.10 or later.

```bash
git clone https://github.com/nchertog/CashPilot.git
cd CashPilot
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Forecasting and scenario analysis work without Groq credentials. To enable the AI Analyst for local testing, provide a key through the environment:

```bash
export GROQ_API_KEY="your-groq-api-key"
# Optional; this is the default:
export GROQ_MODEL="openai/gpt-oss-120b"
python -m streamlit run app.py
```

Or add the key to `.streamlit/secrets.toml` (already ignored by Git):

```toml
GROQ_API_KEY = "your-groq-api-key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

Restart Streamlit after changing secrets. Never put a real key in source files or commit history. The AI Analyst requires both the 18+ confirmation and consent checkboxes before a submitted prompt can call Groq. Use fictional or non-sensitive information. No paid billing is enabled by CashPilot; Groq account billing and model access are controlled by the account owner.

## Project structure

```text
cashflow_app/
  ai_analyst.py       Groq client, context minimization, limits, tool validation
  model.py            Transaction validation and deterministic forecast
  scenarios.py        Reusable scenario and comparison calculations
scripts/
  diagnose_groq.py    Staged live provider and function-calling diagnostic
legal/                Privacy, terms, third-party, and AI notices
docs/                 Detailed privacy and deployment safeguards
tests/                Financial, scenario, provider, and Streamlit tests
app.py                Streamlit application
requirements.txt      Runtime dependencies
```

## Testing

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The unit tests verify financial calculations, scenario inputs, provider request structure and tool-response roles, local usage limits, and Streamlit navigation/state. Mocked tests do not contact Groq. For a real staged request test after setting `GROQ_API_KEY`, run:

```bash
python scripts/diagnose_groq.py
```

That script tests basic generation, independent tool calling, a local scenario result, and the complete CashPilot tool workflow. Live API requests use your Groq account and its current quota/billing configuration.

## Limitations, privacy, and security

- CashPilot does not persist forecast records to an application database; Streamlit session memory is not durable storage or a deletion guarantee.
- AI requests are optional and require 18+ confirmation and consent. Never submit sensitive, confidential, or personal data.
- The AI can produce inaccurate explanations. Review assumptions and calculated results; users remain responsible for decisions.
- Limits are 2 user turns/minute and 10/day per session, plus 5 provider calls/minute and 60/day per app process. The process limit is not shared across replicas; public multi-instance use requires shared abuse and rate controls.
- Groq retention settings are account-managed and cannot be verified by this application. Review provider terms and Data Controls before use.
- No application has been deployed and no paid billing has been activated by this project.

See [privacy and deployment safeguards](docs/privacy-and-deployment.md) for details.
