"""Run staged Gemini connectivity, function-call, and CashPilot workflow checks.

Requires GEMINI_API_KEY (or GOOGLE_API_KEY) in this process environment. No key,
customer data, or model response is printed; the function check uses synthetic data.
"""
from __future__ import annotations

import importlib.metadata
import os
from pathlib import Path
import sys

import pandas as pd
from google import genai
from google.genai import types

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cashflow_app.ai_analyst import (DEFAULT_MODEL, ask_gemini,
    build_function_response_content, log_ai_failure, safe_business_context)
from cashflow_app.model import stable_customer_id


def report_error(label: str, exc: Exception, model: str) -> None:
    log_ai_failure(exc, model, label)
    print(f"{label}: FAILED ({type(exc).__name__}; HTTP {getattr(exc, 'code', 'n/a')}; status {getattr(exc, 'status', 'n/a')})")


def main() -> int:
    version=importlib.metadata.version("google-genai")
    model=os.getenv("GEMINI_MODEL",DEFAULT_MODEL)
    key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    print(f"google-genai SDK: {version}")
    print(f"Model configured: {model}")
    print(f"API credential present: {'yes' if key else 'no'} (value hidden)")
    if not key:
        print("LIVE CHECKS SKIPPED: set GEMINI_API_KEY in this terminal, then rerun this script.")
        return 2

    client=genai.Client(api_key=key,http_options=types.HttpOptions(timeout=30000,
        retry_options=types.HttpRetryOptions(attempts=1)))
    try:
        try:
            response=client.models.generate_content(model=model,contents="Reply with exactly READY.",
                config=types.GenerateContentConfig(max_output_tokens=16))
            if not response.text: raise RuntimeError("The model returned no text.")
            print("1. Basic text generation: PASS")
            print("2. Credentials accepted; configured model is reachable: PASS")
        except Exception as exc:
            report_error("1. Basic text generation",exc,model); return 1

        try:
            declaration=types.FunctionDeclaration(name="return_probe",description="Return the constant probe result.",
                parameters_json_schema={"type":"object","properties":{"label":{"type":"string"}},"required":["label"]})
            tool=types.Tool(function_declarations=[declaration])
            first=client.models.generate_content(model=model,
                contents="Call return_probe exactly once with label set to probe. Do not answer without calling it.",
                config=types.GenerateContentConfig(tools=[tool],tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")),max_output_tokens=100))
            calls=first.function_calls or []
            if len(calls)!=1 or calls[0].name!="return_probe":
                raise RuntimeError("Gemini did not return the expected function call.")
            result={"result":"probe-ok"}
            function_response=build_function_response_content(types,"return_probe",result)
            follow=client.models.generate_content(model=model,contents=[types.UserContent(parts=[
                types.Part.from_text(text="Call return_probe exactly once with label set to probe.")]),
                first.candidates[0].content,function_response],config=types.GenerateContentConfig(
                    tools=[tool],tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE")),
                    max_output_tokens=100))
            if not follow.text: raise RuntimeError("Gemini returned no function-call explanation.")
            print("3. Function calling and tool-result follow-up: PASS")
        except Exception as exc:
            report_error("2. Function calling",exc,model); return 1

        try:
            cid=stable_customer_id("Synthetic Example")
            customers=pd.DataFrame([{"customer_id":cid,"name":"Synthetic Example","max_delay_days":0}],
                columns=["customer_id","name","max_delay_days"])
            transactions=pd.DataFrame([{"transaction_id":"synthetic-invoice","customer_id":cid,
                "day":10,"description":"Synthetic invoice","amount":10000.0,"repeat_every_days":0},
                {"transaction_id":"synthetic-rent","customer_id":"","day":1,
                "description":"Synthetic rent","amount":-2000.0,"repeat_every_days":30}])
            baseline={"ending_cash":13000.0,"shortage_probability":0.0}
            context=safe_business_context(transactions,customers,5000,60,baseline,{cid:0})
            answer,calculated=ask_gemini("Call analyze_scenario to calculate what changes if Synthetic Example pays 5 days late.",
                [],model=model,context=context,transactions=transactions,customers=customers,
                starting_cash=5000,days=60,max_delays={cid:0})
            if calculated is None: raise RuntimeError("The workflow completed without a financial tool call.")
            print("4. Complete CashPilot analyst workflow: PASS (synthetic forecast; calculated tool result received)")
        except Exception as exc:
            report_error("3. Complete CashPilot workflow",exc,model); return 1
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
