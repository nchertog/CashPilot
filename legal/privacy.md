# Draft privacy notice

CashPilot keeps uploaded and manually entered transactions in the active Streamlit session and does not write them to an application database. Session memory is not durable storage and is not a deletion guarantee. The Streamlit host and operating environment may process their own operational data.

## AI Analyst

The AI Analyst is optional. To use it, a person must confirm they are at least 18 and consent to sending their question, recent conversation, and limited forecast details to Groq. Details can include starting cash, forecast length, calculated metrics, customer labels, payment amounts and dates, and up to 20 expense descriptions for expense analysis. The AI may return a request for a scenario calculation; CashPilot validates and runs that calculation locally. It cannot modify the original transaction data.

Groq states inference prompts and outputs are not retained by default but may be temporarily logged for reliability or abuse monitoring for up to 30 days. Account administrators can enable Zero Data Retention in Groq Data Controls. CashPilot cannot inspect the provider account's setting. Do not send sensitive, confidential, or personal information. The analyst provides financial modeling and educational decision support, not professional financial advice. Users must review assumptions and remain responsible for decisions. See the [third-party services inventory](third-party-services.md) and [deployment notes](../docs/privacy-and-deployment.md).
