# Privacy Notice — Draft for review

**Status:** Draft only. This is not legal advice and is not ready to publish. The operator must identify the business/legal entity, contact, hosting provider, retention controls, and applicable jurisdictions before release.

## What CashPilot processes

CashPilot processes cash-flow rows, customer labels, forecast settings, scenario assumptions, and calculated results to provide forecasting. CSV uploads and edits are handled by the running app. This application does not intentionally write forecast contents to a database or local data file. Streamlit session state and the session-local simulation cache keep working values in server memory for the active session; memory may be cleared when a session ends or the app restarts. This is not a guaranteed deletion schedule.

The application does not add analytics, advertising trackers, custom cookies, or third-party font requests. Streamlit uses its normal session and connection mechanisms to operate the app. The deployment host may keep infrastructure logs; the host has not been selected in this draft, so its collection and retention practices must be reviewed and described before launch.

## Gemini and financial information

Gemini is disabled by default in the public release. The local unpaid-service preview can send free-text questions and the unchanged fictional demo dataset after the user checks the consent box. Users must keep questions fictional and must not include sensitive, confidential, or personal information. Google’s unpaid-service terms allow prompts and responses to be used to improve Google products and permit human review. Local paid-service mode can send more forecast information only when the operator explicitly enables it; it is off by default. The AI Analyst page describes the information included for that mode. Google processes requests under its applicable terms.

## Security and contact

API keys must be stored in environment variables or Streamlit secrets, never in source control. No security certification or guaranteed security level is claimed. Add a monitored privacy contact and incident process before publication.
