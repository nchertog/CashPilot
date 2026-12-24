import unittest
import pandas as pd
import os
import logging
from types import SimpleNamespace
from unittest.mock import patch

from cashflow_app.model import empty_customers, stable_customer_id
from cashflow_app.scenarios import build_scenario, compare_scenario, rank_expense_risk
from cashflow_app.ai_analyst import (run_scenario_tool, ask_gemini,
    safe_business_context, log_ai_failure, build_function_response_content,
    gemini_access_allowed)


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

    def test_gemini_function_call_path_uses_validated_calculator(self):
        tool_calls = []
        cid=self.customers.iloc[0].customer_id
        from google.genai import types
        class Models:
            def __init__(self): self.calls=0
            def generate_content(self, *, model, contents, config):
                self.calls+=1
                if self.calls==1:
                    declaration=config.tools[0].function_declarations[0]
                    self.asserted_name=declaration.name
                    args={"scenario_json":'{"customer_delays":{"'+cid+'":10}}'}
                    part=types.Part(function_call=types.FunctionCall(name=declaration.name,args=args),
                                    thought_signature=b"opaque-test-signature")
                    candidate_content=types.Content(role="model",parts=[part])
                    self.candidate_content=candidate_content
                    return SimpleNamespace(text=None,function_calls=[SimpleNamespace(name=declaration.name,args=args)],
                        candidates=[SimpleNamespace(content=candidate_content)])
                assert config.tools and config.tools[0].function_declarations[0].name=="analyze_scenario"
                assert config.tool_config.function_calling_config.mode=="NONE"
                assert contents[0].role=="user"
                assert contents[1] is self.candidate_content
                assert contents[1].role=="model"
                assert contents[1].parts[0].thought_signature==b"opaque-test-signature"
                assert contents[-1].role=="user"
                assert contents[-1].parts[0].function_response.name=="analyze_scenario"
                tool_calls.extend(contents)
                return SimpleNamespace(text="The calculated ending cash remains $12,000.",function_calls=[])
        class Client:
            def __init__(self, **kwargs): self.models=Models(); self.closed=False
            def close(self): self.closed=True
        context=safe_business_context(self.tx,self.customers,5000,60,{}, {})
        with patch.dict(os.environ,{"GEMINI_API_KEY":"not-a-real-test-key","CASHPILOT_PUBLIC_RELEASE":"false"}), patch("google.genai.Client",Client):
            answer,calculated=ask_gemini("What if A pays 10 days late?",[],model="test-model",context=context,
                transactions=self.tx,customers=self.customers,starting_cash=5000,days=60,max_delays={})
        self.assertIn("calculated ending cash",answer)
        self.assertEqual(calculated["runs"],2000)
        self.assertEqual(len(tool_calls),3)
        self.assertNotIn("description",context["customers"][0]["invoices"][0])

    def test_gemini_policy_fails_closed_for_public_and_unpaid_user_data(self):
        self.assertFalse(gemini_access_allowed(public_release=True,configured=True,paid_service=True,unchanged_demo=True))
        self.assertFalse(gemini_access_allowed(public_release=False,configured=True,paid_service=False,unchanged_demo=False))
        self.assertFalse(gemini_access_allowed(public_release=False,configured=False,paid_service=True,unchanged_demo=True))
        self.assertTrue(gemini_access_allowed(public_release=False,configured=True,paid_service=False,unchanged_demo=True))
        self.assertTrue(gemini_access_allowed(public_release=False,configured=True,paid_service=True,unchanged_demo=False))

    def test_gemini_error_logs_http_code_and_redacts_credentials_and_amounts(self):
        from google.genai.errors import ClientError
        exc=ClientError(400,{"error":{"status":"INVALID_ARGUMENT",
            "message":"Invalid request for $4,200 using secret-token"}})
        with patch.dict(os.environ,{"GEMINI_API_KEY":"secret-token"}), self.assertLogs("cashpilot.gemini",level="ERROR") as logs:
            log_ai_failure(exc,"gemini-3.5-flash-lite","function-result follow-up")
        output="\n".join(logs.output)
        self.assertIn("http_code=400",output)
        self.assertIn("api_status=INVALID_ARGUMENT",output)
        self.assertIn("function-result follow-up",output)
        self.assertNotIn("secret-token",output)
        self.assertNotIn("4,200",output)

    def test_function_response_content_uses_user_role(self):
        from google.genai import types
        item=build_function_response_content(types,"analyze_scenario",{"result":"ok"})
        self.assertEqual(item.role,"user")
        self.assertEqual(len(item.parts),1)
        self.assertEqual(item.parts[0].function_response.name,"analyze_scenario")
        self.assertEqual(item.parts[0].function_response.response,{"result":"ok"})


if __name__ == "__main__": unittest.main()
