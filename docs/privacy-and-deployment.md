# Privacy and deployment safeguards

CashPilot is a local portfolio application. This document describes its current controls and the work that remains before any public deployment. It is not a security certification or legal advice.

## Local data handling

- Transaction tables, customer labels, forecast settings, and scenario assumptions are held in the active Streamlit session. Simulation results are cached in that session (up to eight calculation variants).
- The application does not write forecast records to a database or local data file. Session memory is not durable storage and is not a deletion guarantee.
- Streamlit and the selected deployment host may have their own operational logs, connection state, backups, and retention behavior. Review the actual host configuration before deployment.
- CSV uploads are limited to 10 MB by the current Streamlit configuration.
- CashPilot does not add analytics, advertising, payment processing, a database, or external font requests.

## Gemini modes and data sent

Public-release mode is fail-closed: `CASHPILOT_PUBLIC_RELEASE` defaults to `true`, and Gemini is not available even when a credential is present.

For local development, set `CASHPILOT_PUBLIC_RELEASE=false`. With the unchanged fictional demo and unpaid-service setting, the user must check the consent box before a Gemini request. The free-text prompt and recent conversation are sent along with a capped synthetic forecast context. A user must keep the question fictional too. Google’s unpaid-service terms state that prompts and responses may be used to improve Google products and may be reviewed by people. Do not send sensitive, confidential, or personal information through unpaid service.

Local paid-service mode is separately controlled by `CASHPILOT_GEMINI_PAID_SERVICE=true`. This is an operator attestation, not billing verification. It can send user-entered forecast details after consent. Paid API use can incur charges; this project does not enable billing. Before using that mode, verify the billing project, model quota, data flow, user disclosures, and applicable Google terms.

## Request and computation bounds

- Questions are limited to 2,000 characters; the prompt includes at most eight previous user/assistant turns.
- Forecast context is capped at 4,000 characters, and expense questions include at most 20 expense rows.
- Gemini can make at most one scenario tool call per answer. Scenario JSON is limited to 6,000 characters; the tool validates inputs and caps simulations at 2,000 runs.
- The local client uses a 30-second request timeout and two SDK attempts.
- The app has no shared cross-instance public rate limiter. Public Gemini remains off; these process-local controls are not sufficient to protect an unrestricted public endpoint.

## Credential and log handling

Provide `GEMINI_API_KEY` or `GOOGLE_API_KEY` through the process environment or Streamlit secrets. Never commit a key. `.streamlit/secrets.toml` is ignored by Git. The default model can be changed with `GEMINI_MODEL`.

Developer-side Gemini logs record sanitized request stage, exception type, HTTP/API status, model, and stack frames. They do not intentionally log prompts, financial records, or locals; credential-like values and likely personal numeric values are redacted. Operators still need to review host-level logging and access controls.

## Public deployment checklist

The project does not enable public Gemini. Before reconsidering that restriction, an operator should review Google’s current [Gemini API Additional Terms](https://ai.google.dev/gemini-api/terms), the [Prohibited Use Policy](https://policies.google.com/terms/generative-ai/use-policy), available regions, age requirements, and whether the API project is on paid service. Google’s terms state that the API is paid only when accessed through a Cloud project associated with an active billing account; that status is not inferred by this app.

A production design also needs authentication/abuse controls, shared rate and spend limits, key rotation, data minimization, incident response, provider and hosting retention review, and publication-ready privacy/terms disclosures. No billing or public access has been activated in this project.

Related draft notices: [`privacy.md`](../legal/privacy.md), [`third-party-services.md`](../legal/third-party-services.md), [`terms.md`](../legal/terms.md), and [`financial-ai-disclaimer.md`](../legal/financial-ai-disclaimer.md).
