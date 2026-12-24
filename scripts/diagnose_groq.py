"""Run staged live Groq connectivity, tool-use, and CashPilot workflow checks.

Set GROQ_API_KEY in this terminal or Streamlit secrets are not read by this CLI.
Never prints credentials or prompt contents.
"""
from __future__ import annotations

import importlib.metadata
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from groq import Groq

from cashflow_app.ai_analyst import DEFAULT_MODEL, ask_groq, run_scenario_tool, safe_business_context
from cashflow_app.model import stable_customer_id


def main() -> int:
    key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL)
    print(f"Groq SDK: {importlib.metadata.version('groq')}")
    print(f"Configured model: {model}")
    if not key:
        print("LIVE CHECKS SKIPPED: set GROQ_API_KEY in this terminal, then rerun.")
        return 2
    cid = stable_customer_id("Synthetic Example")
    customers = pd.DataFrame([{"customer_id": cid, "name": "Synthetic Example", "max_delay_days": 0}])
    transactions = pd.DataFrame([
        {"transaction_id": "invoice-1", "customer_id": cid, "day": 10, "description": "Synthetic invoice", "amount": 12000.0, "repeat_every_days": 0},
        {"transaction_id": "rent-1", "customer_id": "", "day": 1, "description": "Synthetic rent", "amount": -2000.0, "repeat_every_days": 30},
    ])
    # Independent ledger: $6,000 opening + $12,000 invoice - two $2,000 rent
    # occurrences (days 1 and 31) = $14,000 at day 60. The day-10 invoice
    # remains inside the horizon after a five-day delay.
    expected_ending_cash = 6000.0 + 12000.0 - (2 * 2000.0)
    metrics = {"Ending cash": expected_ending_cash, "Minimum cash": 4000.0,
               "Probability of cash shortage": 0.0, "Reserve": 0.0}
    context = safe_business_context(transactions, customers, 6000, 60, metrics, {cid: 0})

    client = Groq(api_key=key, max_retries=0, timeout=30)
    tool = {"type": "function", "function": {"name": "diagnostic_echo", "description": "Return a fixed string for a tool-use check.",
        "parameters": {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}}}
    try:
        basic = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with the word ready."}], max_completion_tokens=80)
        if not basic.choices[0].message.content:
            raise RuntimeError("Basic text request returned no message.")
        print("Basic text generation: PASS")
        called = client.chat.completions.create(model=model,
            messages=[{"role": "user", "content": "Call diagnostic_echo with value ok."}], tools=[tool],
            tool_choice={"type": "function", "function": {"name": "diagnostic_echo"}}, max_completion_tokens=120)
        message = called.choices[0].message
        if not message.tool_calls or message.tool_calls[0].function.name != "diagnostic_echo":
            raise RuntimeError("Forced function call was not returned.")
        args = json.loads(message.tool_calls[0].function.arguments)
        follow = client.chat.completions.create(model=model, messages=[
            {"role": "user", "content": "Call diagnostic_echo with value ok."},
            message.model_dump(exclude_none=True),
            {"role": "tool", "tool_call_id": message.tool_calls[0].id, "content": json.dumps({"echo": args["value"]})}],
            tools=[tool], tool_choice="none", max_completion_tokens=120)
        if not follow.choices[0].message.content:
            raise RuntimeError("Tool follow-up returned no explanation.")
        print("Function calling and tool response: PASS")
    finally:
        client.close()

    result = run_scenario_tool(json.dumps({"customer_delays": {cid: 5}}), transactions=transactions,
        customers=customers, starting_cash=6000, days=60, max_delays={}, runs=50)
    actual_ending_cash = result["deterministic"]["scenario"]["Ending cash"]
    if actual_ending_cash != expected_ending_cash:
        raise RuntimeError(f"Local scenario ending cash was ${actual_ending_cash:,.2f}; "
                           f"the independent dated-cash-flow ledger expects ${expected_ending_cash:,.2f}.")
    answer, calculated = ask_groq("Call analyze_scenario to calculate what changes if Synthetic Example pays 5 days late.",
        [], model=model, context=context, transactions=transactions, customers=customers,
        starting_cash=6000, days=60, max_delays={cid: 0})
    if not answer or not calculated:
        raise RuntimeError("Complete CashPilot function-calling workflow returned no calculated result.")
    generated_assumptions = calculated["applied_assumptions"]
    print("Groq scenario arguments: " + json.dumps(generated_assumptions, sort_keys=True))
    customer_delay = int(generated_assumptions.get("customer_delays", {}).get(cid, 0))
    invoice_delay = int(generated_assumptions.get("invoice_delays", {}).get("invoice-1", 0))
    if customer_delay + invoice_delay != 5 or set(generated_assumptions) - {"customer_delays", "invoice_delays"}:
        raise RuntimeError("Groq returned scenario assumptions different from the requested five-day payment delay.")
    if calculated["deterministic"]["scenario"]["Ending cash"] != expected_ending_cash:
        raise RuntimeError("Groq's five-day-delay scenario does not match the independent $14,000 ledger.")
    print("CashPilot scenario engine: PASS")
    print("Complete AI Analyst workflow: PASS")
    print(f"Scenario tool runs: {calculated['runs']}; seed: {calculated['seed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
