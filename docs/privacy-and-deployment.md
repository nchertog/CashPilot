# Privacy and deployment notes

CashPilot is financial modeling and educational decision support. It is not a professional financial advisory service. This document describes the current data flow and safeguards; it is not a security certification or legal advice.

## Groq AI Analyst data flow

When the user confirms they are 18 or older, consents, and submits a question, CashPilot sends the question, recent conversation, and a compact forecast context to Groq's Chat Completions API. The context can include starting cash, forecast duration, aggregate metrics, customer names and IDs, payment dates and amounts, and up to 20 expense descriptions for expense questions. Transaction labels and descriptions are marked as untrusted data. The AI tool call returns scenario assumptions; Python validates and calculates them locally. Original transaction data is not modified.

The Analyst is available locally and in public-release mode when `GROQ_API_KEY` is configured. Users must be 18 or older. They must consent before sending a question. The app identifies CashPilot as educational decision support, distinguishes modeled calculations from interpretation, and leaves business decisions to users. Do not submit sensitive, confidential, or personal information.

Groq states that inference prompts and outputs are not retained by default, but may be temporarily logged for reliability or abuse monitoring for up to 30 days. An organization administrator can enable Zero Data Retention in Groq Data Controls; CashPilot cannot inspect or set that account option. Review [Groq's data policy](https://console.groq.com/docs/your-data) and [Services Agreement](https://console.groq.com/docs/legal/services-agreement) for current terms. Groq's agreement says its AI Model Services should not be used for professional financial advice; CashPilot is designed to calculate and explain user-specified modeled outcomes for educational decision support, not issue authoritative advice.

## Request limits

- Per session: 2 submitted questions per minute and 10 per day. Counters remain when changing datasets or clearing chat during the Streamlit session.
- Per server process: 5 provider API calls per minute and 60 per day. A scenario answer can use two provider calls (initial tool request and explanation).
- Questions are limited to 2,000 characters; recent history is capped at eight user/assistant turns; forecast context is capped at 4,000 characters.
- At most one scenario tool call is accepted per answer. Scenario JSON is capped at 6,000 characters and simulations are capped at 2,000 runs.
- SDK retries are disabled and requests time out after 30 seconds.

These controls are in-process, not shared across multiple app workers or replicas. A public multi-instance deployment needs a shared limiter and stronger abuse controls. The application-level caps are below the published Groq Free Plan GPT-OSS-120B limits shown in Groq's rate-limit documentation, but Groq limits can vary by account and change. Check your account's current limit page. This project does not enable paid billing.

## Credentials and logs

Set `GROQ_API_KEY` in the process environment or `.streamlit/secrets.toml` (ignored by Git). The model is configurable with `GROQ_MODEL` and defaults to `openai/gpt-oss-120b`. Never commit credentials. Developer logs include a sanitized stage, exception type, status code, model name, and stack frames. They do not include prompt bodies, financial context, or local variables; likely amounts, emails, and credential values are redacted. Review hosting logs and access controls separately.

## Before public deployment

A public deployment still needs operator review of Groq's current terms and Data Controls, hosting retention, authentication/abuse prevention, a shared rate limiter across instances, key rotation, accessibility, incident response, and publication-ready privacy and terms disclosures. The app's age confirmation and in-process limits do not replace those controls. This work does not deploy the app or enable billing.

Related notices: [Privacy](../legal/privacy.md), [Third-party services](../legal/third-party-services.md), [Terms](../legal/terms.md), and [AI decision-support notice](../legal/financial-ai-disclaimer.md).
