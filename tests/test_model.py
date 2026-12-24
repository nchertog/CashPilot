import unittest

import numpy as np
import pandas as pd

from cashflow_app.model import (
    calculate_cash_balance, empty_customers, empty_transactions, ensure_customer,
    normalize_import, simulate_cash_paths, stable_customer_id, validate_transactions,
)


class ForecastModelTests(unittest.TestCase):
    def test_period_changes_preserve_data_and_recurring_expenses(self):
        _, cid = ensure_customer(empty_customers(), "Maple Street Bakery")
        tx = validate_transactions(pd.DataFrame([
            {"transaction_id": "invoice-1", "customer_id": cid, "day": 10, "description": "Invoice 1", "amount": 500, "repeat_every_days": 0},
            {"transaction_id": "invoice-2", "customer_id": cid, "day": 80, "description": "Invoice 2", "amount": 300, "repeat_every_days": 0},
            {"transaction_id": "payroll", "customer_id": "", "day": 30, "description": "Payroll", "amount": -100, "repeat_every_days": 30},
            {"transaction_id": "rent", "customer_id": "", "day": 20, "description": "Rent", "amount": -200, "repeat_every_days": 30},
        ]))
        self.assertEqual(len(validate_transactions(tx, 30)), 4)
        expected = {30: 1200, 60: 900, 90: 900, 150: 300, 365: -1800}
        for days, total in expected.items():
            with self.subTest(days=days):
                self.assertEqual(calculate_cash_balance(tx, 1000, days).iloc[-1], total)
        self.assertEqual(len(tx), 4)

    def test_delay_applied_before_horizon_filter(self):
        cid = stable_customer_id("Maple Street Bakery")
        tx = validate_transactions(pd.DataFrame([{"transaction_id": "late", "customer_id": cid, "day": 58,
            "description": "Late invoice", "amount": 400, "repeat_every_days": 0}]))
        self.assertEqual(calculate_cash_balance(tx, 1000, 60, {cid: 0}).iloc[-1], 1400)
        self.assertEqual(calculate_cash_balance(tx, 1000, 60, {cid: 5}).iloc[-1], 1000)

    def test_zero_uncertainty_matches_deterministic_and_invoices_share_delay(self):
        cid = stable_customer_id("Maple Street Bakery")
        tx = validate_transactions(pd.DataFrame([
            {"transaction_id": "a", "customer_id": cid, "day": 4, "description": "Invoice A", "amount": 200},
            {"transaction_id": "b", "customer_id": cid, "day": 8, "description": "Invoice B", "amount": 300},
        ]))
        deterministic = calculate_cash_balance(tx, 1000, 20)
        paths = simulate_cash_paths(tx, 1000, 20, {cid: 0}, runs=25, seed=42)
        self.assertTrue(np.all(paths == deterministic.to_numpy()))
        delayed = simulate_cash_paths(tx, 1000, 20, {cid: 4}, runs=100, seed=42)
        for path in delayed:
            receipt_days = np.flatnonzero(np.diff(path) > 0)
            self.assertEqual(len(receipt_days), 2)
            self.assertEqual(receipt_days[1] - receipt_days[0], 4)

    def test_custom_import_and_multiple_invoices(self):
        raw = pd.DataFrame({"Payment day": [5, 35, 20], "Payer": ["Cedar & Finch", "Cedar & Finch", "Crew"],
                            "Memo": ["Invoice 1", "Invoice 2", "Payroll"], "Value": [1200, 800, -700], "Cycle": [0, 0, 14]})
        mapping = {"day": "Payment day", "customer": "Payer", "description": "Memo", "amount": "Value",
                   "repeat_every_days": "Cycle", "transaction_id": None}
        tx, people = normalize_import(raw, mapping)
        cid = people.loc[people.name.eq("Cedar & Finch"), "customer_id"].iloc[0]
        self.assertEqual(len(tx[tx.customer_id.eq(cid)]), 2)
        self.assertEqual(tx.loc[tx.description.eq("Payroll"), "customer_id"].iloc[0], people.loc[people.name.eq("Crew"), "customer_id"].iloc[0])
        self.assertEqual(len(people), 2)

    def test_no_customer_dataset(self):
        empty = validate_transactions(empty_transactions(), 30)
        balance = calculate_cash_balance(empty, 2500, 365)
        paths = simulate_cash_paths(empty, 2500, 365, {}, runs=20)
        self.assertTrue((balance == 2500).all())
        self.assertTrue((paths == 2500).all())

    def test_invalid_and_empty_data_messages(self):
        cases = [
            (pd.DataFrame([{"day": "later", "description": "Rent", "amount": -200}]), "numeric payment day"),
            (pd.DataFrame([{"day": 1, "description": "Rent", "amount": "bad"}]), "finite numeric amount"),
        ]
        for data, message in cases:
            with self.assertRaisesRegex(ValueError, message):
                validate_transactions(data)
        with self.assertRaisesRegex(ValueError, "Repeat interval"):
            validate_transactions(pd.DataFrame([{"day": 1, "description": "Rent", "amount": -200,
                                                 "repeat_every_days": "monthly-ish"}]))
        with self.assertRaisesRegex(ValueError, "no transaction rows"):
            normalize_import(pd.DataFrame(columns=["day", "description", "amount"]),
                             {"day": "day", "description": "description", "amount": "amount"})

    def test_duplicate_stable_ids_rejected(self):
        rows = [{"transaction_id": "same", "day": 1, "description": "Invoice", "amount": 50},
                {"transaction_id": "same", "day": 2, "description": "Invoice", "amount": 60}]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_transactions(pd.DataFrame(rows))


if __name__ == "__main__":
    unittest.main()
