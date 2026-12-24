<p align="center">
  <img src="static/assets/cashpilot-wordmark.svg" alt="CashPilot" width="340">
</p>

<h1 align="center">Cash flow planning with a clearer view of liquidity risk.</h1>

<p align="center">
  Deterministic forecasts, seeded Monte Carlo simulations, combined what-if scenarios, and an optional Gemini financial analyst — built in Python and Streamlit.
</p>

---

## Product overview

CashPilot helps a business owner or finance team explore how expected receipts, operating outflows, payment timing, and hiring plans may affect cash. Start with a fictional demo, enter transactions manually, or map columns from a CSV. The dashboard separates the scheduled forecast from probabilistic results so the source of each metric is clear.

The application is a local portfolio project. It has not been publicly deployed, and Gemini is disabled in public-release mode.

## Application screenshots

Screenshots using the fictional demo data are not currently checked into this workspace. Add captures to `docs/screenshots/` and link them here when available; no placeholder or illustrative image is presented as an application screenshot.

## Key features

- **Cash forecasting:** Edit expected cash flows, starting cash, and a 30–365 day forecast period. One-time and recurring entries are supported.
- **CSV and manual entry:** Map unfamiliar CSV columns, preview imported rows, or build a forecast without uploading a file. A blank template and populated example are available in the upload workflow.
- **Probabilistic liquidity analysis:** Run 10,000 seeded Monte Carlo paths in the main forecast, with payment uncertainty configurable by customer.
- **Liquidity metrics:** Review projected ending and minimum cash, the first deterministic shortage date, simulated cash shortage probability, and the additional reserve for a 95% modeled coverage target.
- **Combined scenario analysis:** Combine customer or invoice delays, partial payments, new customer receipts, unexpected expenses, and multiple hires or employee groups. Compare each scenario with the unchanged source forecast.
- **Conversational Gemini Analyst:** Ask free-text questions about the local fictional demo, follow up within the active session, and request calculations through a validated, read-only scenario function.

## Technical stack

| Area | Implementation |
| --- | --- |
| Application | Python, Streamlit |
| Financial data | pandas, NumPy |
| Charts | Altair |
| Optional AI | Google Gen AI SDK (`google-genai`) with Gemini function calling |
| Tests | Python `unittest`, Streamlit `AppTest` |

## Financial modeling and Monte Carlo methodology

CashPilot’s deterministic path applies scheduled transactions to starting cash and expands recurring entries through the selected horizon. It does not randomly shift customer payments. The model keeps rows outside the selected horizon so they can return when the horizon is extended.

The main dashboard runs **10,000 seeded simulation paths** (seed `42`). In each path, every customer receives one whole-day delay drawn uniformly from zero through that customer’s configured maximum, inclusive. The sampled customer delay is shared across that customer’s invoices within the path. Payments shifted beyond the forecast horizon are excluded from that path’s in-horizon receipts.

Cash shortage probability is the proportion of paths whose minimum daily balance is below zero. The additional reserve at the **95% modeled coverage target** is `max(0, -5th percentile of simulated minimum cash)`. Daily 5th–95th percentile bands describe modeled cash balances at each forecast day; they are not a confidence interval for ending cash. Scenario comparisons use 2,000 seeded paths for responsiveness.

For equations, timing details, and edge cases, see [Financial model and assumptions](docs/financial-model.md).

## Gemini AI Analyst and function-calling architecture

The AI Analyst receives a capped forecast context and recent conversation history. For scenario questions, Gemini can request one `analyze_scenario` function call. CashPilot validates the proposed assumptions, runs the existing Python scenario and simulation functions locally, and returns the calculated results to Gemini for explanation. Tool calls do not mutate the user’s original transaction data. The application’s forecasts and scenario tools remain available without Gemini.

Local unpaid Gemini access is limited to the unchanged fictional demo and requires explicit consent. Free-text prompts and recent conversation are still sent to Google, so keep questions fictional. Google’s unpaid-service terms allow prompts and responses to be used to improve products and permit human review. Do not submit sensitive, confidential, or personal information. Gemini output is an interpretation, not professional financial advice. Public-facing Gemini stays disabled by default.

See [Gemini data flow and deployment safeguards](docs/privacy-and-deployment.md) and the draft [privacy notice](legal/privacy.md), [third-party services inventory](legal/third-party-services.md), and [financial AI disclaimer](legal/financial-ai-disclaimer.md).

## Local installation and setup

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

The forecast and scenario features work without an API key. To enable local Gemini with the fictional demo, configure the local environment before starting Streamlit:

```bash
export CASHPILOT_PUBLIC_RELEASE=false
export CASHPILOT_GEMINI_PAID_SERVICE=false
export GEMINI_API_KEY="your-gemini-api-key"
# Optional; this is the default model.
export GEMINI_MODEL="gemini-3.5-flash-lite"
python3 -m streamlit run app.py
```

Alternatively, place the key in `.streamlit/secrets.toml` (this file is ignored by Git):

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

Restart Streamlit after changing environment variables or secrets. Keep credentials out of source files, screenshots, and commits. `CASHPILOT_GEMINI_PAID_SERVICE=true` is an operator attestation for a project using Google’s paid service; it does not verify billing and is not enabled here. Paid API use can incur charges. Do not enable it without an explicit billing decision and privacy review.

## Project structure

```text
.
├── app.py                         # Streamlit interface and session workflow
├── cashflow_app/
│   ├── model.py                   # Validation, forecast paths, Monte Carlo engine
│   ├── scenarios.py               # Scenario builder and forecast comparisons
│   └── ai_analyst.py              # Gemini context, tool validation, and calls
├── legal/                         # Draft disclosures for review
├── scripts/diagnose_gemini.py     # Local Gemini diagnostic
├── static/assets/                 # CashPilot SVG branding
├── tests/                         # Model, scenario, and Streamlit tests
├── docs/                          # Modeling and deployment detail
└── requirements.txt
```

## Testing

Run the repository test suite with:

```bash
python3 -m unittest discover -s tests -v
```

Tests cover forecast periods, transaction validation, CSV workflows, scenario calculations, privacy gates, and the Gemini tool-call message structure. The function-calling regression test uses a local mock; it does not contact Gemini. A real API request requires an operator-configured credential and may incur cost depending on the Google project and quota.

## Limitations, privacy, and security

- Forecasts depend on user-entered dates, amounts, recurrence, and customer delay assumptions. Monte Carlo results describe those assumptions and are not guarantees.
- Transaction and scenario data live in the active Streamlit session and simulation results are cached in session memory. The application does not write forecast records to a database or file; this is not a guaranteed deletion schedule. Hosting logs and retention require a separate review.
- Public-release mode disables Gemini even when a key is configured. There is no public Gemini access or shared multi-instance request limiter in this project.
- API credentials belong in environment variables or ignored Streamlit secrets. Developer logs omit prompts and financial records and redact credential-like strings.
- Draft legal disclosures are not publication-ready or legal advice. A real deployment needs an identified operator, reviewed hosting and retention practices, applicable region and age controls, and appropriate legal review.

More detail: [privacy and deployment safeguards](docs/privacy-and-deployment.md), [draft terms](legal/terms.md), and [third-party services](legal/third-party-services.md).
