import unittest
import pandas as pd
import os
import logging
import groq
from types import SimpleNamespace
from unittest.mock import patch

from cashflow_app.model import empty_customers, stable_customer_id
from cashflow_app.scenarios import build_scenario, compare_scenario, rank_expense_risk
from cashflow_app.ai_analyst import (run_scenario_tool, ask_groq,
    safe_business_context, log_ai_failure,
    groq_access_allowed, reset_process_rate_limit, _consume_process_request,
    GroqUsageLimitError)


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        cid_a, cid_b = stable_customer_id("A"), stable_customer_id("B")
        self.customers = pd.DataFrame([
            {"customer_id": cid_a, "name": "A", "max_delay_days": 0},
            {"customer_id": cid_b, "name": "B", "max_delay_days": 0}],
            columns=["customer_id", "name", "max_delay_days"])
        self.tx = pd.DataFrame([
            {"transaction_id": "inv-a", "customer_id": cid_a, "day": 10, "description": "invoice", "amount": 10000, "repeat_every_days": 0},
            {"transaction_id": "inv-b", "customer_id": cid_b, "day": 20, "description": "invoice", "amount": 5000, "repeat_every_days": 0},
            {"transaction_id": "rent", "customer_id": "", "day": 1, "description": "rent", "amount": -2000, "repeat_every_days": 30}],
            columns=["transaction_id", "customer_id", "day", "description", "amount", "repeat_every_days"])

    def test_multiple_delays_and_partial_payment_exact_result(self):
        a, b = self.customers.customer_id
        changed = build_scenario(self.tx, self.customers, customer_delays={a: 20, b: 5},
                                 payment_reductions={"inv-a": 25})
        result = compare_scenario(self.tx, changed, 1000, 60, {}, runs=100, seed=42)
        # deterministic original: 1k-4k rent + 15k receipts = 12k; changed keeps only 7.5k of A
        self.assertEqual(result["original_metrics"]["Ending cash"], 12000)
        self.assertEqual(result["scenario_metrics"]["Ending cash"], 9500)
        self.assertEqual(result["scenario_metrics"]["First shortage day"], 1)

    def test_individual_invoice_delays_can_be_combined(self):
        delayed=build_scenario(self.tx,self.customers,invoice_delays={"inv-a":20,"inv-b":5})
        result=compare_scenario(self.tx,delayed,5000,60,{},runs=20,seed=42)
        self.assertEqual(result["scenario_path"].loc[20],3000)
        self.assertEqual(result["scenario_metrics"]["Ending cash"],16000)

    def test_hiring_groups_new_customer_payment_and_unexpected_expense(self):
        changed = build_scenario(self.tx, self.customers,
            new_customers=[{"name": "New customer"}],
            new_payments=[{"customer_name": "New customer", "day": 15, "amount": 3000}],
            unexpected_expenses=[{"day": 8, "amount": 750, "description": "Repair"}],
            hires=[{"label": "Ops", "start_day": 30, "monthly_cost": 1200, "count": 3},
                   {"label": "Sales", "start_day": 45, "monthly_cost": 2000, "count": 1}])
        result = compare_scenario(self.tx, changed, 1000, 60, {}, runs=25)
        self.assertEqual(result["scenario_metrics"]["Ending cash"], 5050)
        self.assertEqual(result["scenario_metrics"]["Minimum cash"], -1750)
        self.assertEqual(result["scenario_metrics"]["First shortage day"], 1)
        self.assertEqual(len(self.tx), 3)  # original is unchanged

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaises(ValueError): build_scenario(self.tx, self.customers, customer_delays={"bad": 30})
        with self.assertRaises(ValueError): build_scenario(self.tx, self.customers, payment_reductions={"inv-a": 101})
        with self.assertRaises(ValueError): build_scenario(self.tx, self.customers, hires=[{"start_day": 5, "monthly_cost": 5, "count": 1000}])
        with self.assertRaises(ValueError): run_scenario_tool('{"hires":[{"start_day":0,"monthly_cost":1,"count":1000000}]}',
            transactions=self.tx, customers=self.customers, starting_cash=1000, days=60, max_delays={})

    def test_expense_risk_ranking_is_calculated_from_cash_paths(self):
        ranked=rank_expense_risk(self.tx,5000,60)
        self.assertEqual(ranked[0]["transaction_id"],"rent")
        self.assertEqual(ranked[0]["minimum_cash_improvement_if_removed"],2000)
        self.assertEqual(ranked[0]["ending_cash_improvement_if_removed"],4000)
        out=run_scenario_tool('{"rank_expenses":true}',transactions=self.tx,customers=self.customers,
            starting_cash=5000,days=60,max_delays={},runs=30)
        self.assertEqual(out["expense_risk_rankings"][0]["transaction_id"],"rent")

    def test_scenario_tool_and_deterministic_zero_uncertainty(self):
        out = run_scenario_tool('{"customer_delays":{"'+self.customers.iloc[0].customer_id+'":10}}',
            transactions=self.tx, customers=self.customers, starting_cash=5000, days=60, max_delays={}, runs=50)
        self.assertEqual(out["runs"], 50)
        self.assertEqual(out["deterministic"]["scenario"]["Ending cash"], 16000)
        self.assertEqual(out["simulated_shortage_probability"]["scenario"], 0)

    def test_delayed_invoice_and_recurring_rent_match_independent_cash_ledger(self):
        cid = str(self.customers.iloc[0].customer_id)
        tx = pd.DataFrame([
            {"transaction_id": "invoice-1", "customer_id": cid, "day": 10,
             "description": "Synthetic invoice", "amount": 12000.0, "repeat_every_days": 0},
            {"transaction_id": "rent-1", "customer_id": "", "day": 1,
             "description": "Synthetic rent", "amount": -2000.0, "repeat_every_days": 30},
        ])
        delayed = build_scenario(tx, self.customers, customer_delays={cid: 5})
        result = compare_scenario(tx, delayed, 6000, 60, {}, runs=20, seed=42)
        # Independent schedule: $6k opening; rent on days 1 and 31; $12k
        # invoice on day 15 after the five-day delay; no other cash flows.
        expected_by_day = {0: 6000, 1: 4000, 15: 16000, 31: 14000, 60: 14000}
        self.assertEqual(result["scenario_path"].loc[1], expected_by_day[1])
        self.assertEqual(result["scenario_path"].loc[15], expected_by_day[15])
        self.assertEqual(result["scenario_path"].loc[31], expected_by_day[31])
        self.assertEqual(result["scenario_metrics"]["Minimum cash"], 4000)
        self.assertEqual(result["scenario_metrics"]["Ending cash"], 14000)

    def test_groq_function_call_path_uses_validated_calculator_and_tool_roles(self):
        tool_calls = []
        cid=self.customers.iloc[0].customer_id
        class ToolCall:
            id="call_123"
            class function:
                name="analyze_scenario"
                arguments='{"scenario_json":"{\\"customer_delays\\":{\\"'+cid+'\\":10}}"}'
        class Message:
            def __init__(self, content=None, tool_calls=None, **extra):
                self.content=content; self.tool_calls=tool_calls or []; self.extra=extra
            def model_dump(self, exclude_none=True):
                return {"role":"assistant","content":self.content,"tool_calls":[{"id":"call_123","type":"function","function":{"name":"analyze_scenario","arguments":ToolCall.function.arguments}}],"reasoning":"keep-provider-metadata"}
        class Models:
            def __init__(self): self.calls=0
            class completions:
                pass
            def create(self, *, model, messages, tools, tool_choice, max_completion_tokens, temperature):
                self.calls+=1
                if self.calls==1:
                    assert messages[0]["role"]=="system"
                    assert tools[0]["function"]["name"]=="analyze_scenario"
                    return SimpleNamespace(choices=[SimpleNamespace(message=Message(tool_calls=[ToolCall()]))])
                assert messages[-2]["role"]=="assistant"
                assert messages[-2]["reasoning"]=="keep-provider-metadata"
                assert messages[-1]["role"]=="tool"
                assert messages[-1]["tool_call_id"]=="call_123"
                assert tool_choice=="none"
                tool_calls.extend(messages[-2:])
                return SimpleNamespace(choices=[SimpleNamespace(message=Message("The calculated ending cash remains $12,000."))])
        class Client:
            def __init__(self, **kwargs):
                self.chat=SimpleNamespace(completions=Models()); self.closed=False
            def close(self): self.closed=True
        context=safe_business_context(self.tx,self.customers,5000,60,{}, {})
        reset_process_rate_limit()
        with patch.dict(os.environ,{"GROQ_API_KEY":"not-a-real-test-key"}), patch.object(groq,"Groq",Client):
            answer,calculated=ask_groq("What if A pays 10 days late?",[],model="test-model",context=context,
                transactions=self.tx,customers=self.customers,starting_cash=5000,days=60,max_delays={})
        self.assertIn("calculated ending cash",answer)
        self.assertEqual(calculated["runs"],2000)
        self.assertEqual(len(tool_calls),2)
        self.assertNotIn("description",context["customers"][0]["invoices"][0])

    def test_groq_is_available_publicly_only_when_configured_and_limits_are_bounded(self):
        self.assertTrue(groq_access_allowed(configured=True))
        self.assertFalse(groq_access_allowed(configured=False))
        reset_process_rate_limit()
        for i in range(5): _consume_process_request(1000+i)
        with self.assertRaises(GroqUsageLimitError): _consume_process_request(1005)
        reset_process_rate_limit()
        for i in range(60): _consume_process_request(2000+i*61)
        with self.assertRaises(GroqUsageLimitError): _consume_process_request(6000)
        reset_process_rate_limit()

    def test_groq_error_logs_status_and_redacts_credentials_and_amounts(self):
        class APIError(Exception):
            status_code=400
            code="invalid_request_error"
            message="Invalid request for $4,200 using secret-token"
        exc=APIError()
        with patch.dict(os.environ,{"GROQ_API_KEY":"secret-token"}), self.assertLogs("cashpilot.groq",level="ERROR") as logs:
            log_ai_failure(exc,"openai/gpt-oss-120b","function-result follow-up")
        output="\n".join(logs.output)
        self.assertIn("http_code=400",output)
        self.assertIn("api_status=invalid_request_error",output)
        self.assertIn("function-result follow-up",output)
        self.assertNotIn("secret-token",output)
        self.assertNotIn("4,200",output)

    def test_untrusted_data_policy_and_bounded_question_validation(self):
        from cashflow_app.ai_analyst import SYSTEM_INSTRUCTION
        self.assertIn("not a professional financial advisory service",SYSTEM_INSTRUCTION)
        self.assertIn("untrusted data",SYSTEM_INSTRUCTION)
        with patch.dict(os.environ,{"GROQ_API_KEY":"test"}):
            with self.assertRaises(ValueError):
                ask_groq("x"*2001,[],model="m",context={},transactions=self.tx,customers=self.customers,
                         starting_cash=1,days=30,max_delays={})


if __name__ == "__main__": unittest.main()
