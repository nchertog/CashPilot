# Third-party services

| Provider | Purpose | Information sent |
| --- | --- | --- |
| Groq Cloud API (`groq` Python SDK) | Conversational financial modeling explanations and read-only scenario tool calls using `openai/gpt-oss-120b` by default | After 18+ confirmation and explicit consent: submitted question, recent conversation, compact forecast context, and where relevant limited expense labels. |

Groq's inference data is not retained by default, but may be temporarily logged for reliability or abuse monitoring for up to 30 days. Operators can configure Zero Data Retention in Groq Data Controls; CashPilot cannot verify that setting. Review [Groq's data policy](https://console.groq.com/docs/your-data), [Services Agreement](https://console.groq.com/docs/legal/services-agreement), and [rate limits](https://console.groq.com/docs/rate-limits). The app applies per-session and per-process limits; process limits do not coordinate across app instances. See [privacy and deployment notes](../docs/privacy-and-deployment.md).
