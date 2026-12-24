# Third-Party Services — Draft inventory

**Status:** Draft for operational verification before publication.

| Service | Current purpose | Data path and release behavior |
| --- | --- | --- |
| Streamlit | Serves the application and maintains browser sessions | Receives application inputs and holds active session state in server memory. Hosting provider is not selected here; its logs and retention must be verified. |
| Google Gemini API (`google-genai`) | Optional conversational analysis and read-only scenario tool calls | Disabled in public-release mode. Local unpaid preview allows free-text questions only about the unchanged fictional demo after consent. Local paid-service mode is operator-controlled and off by default. |

The app removes the Google Fonts network import and does not add analytics, advertising, payment, database, or other external services. Verify transitive package behavior and provider terms for the actual deployment before publication.
