"""Reusable scenario construction and comparison helpers."""
from __future__ import annotations

from uuid import uuid4
import numpy as np
import pandas as pd

from .model import (calculate_cash_balance, empty_customers, empty_transactions,
                    simulate_cash_paths, simulation_metrics, summarize_forecast,
                    stable_customer_id, validate_transactions)

MAX_ITEMS = 100
MAX_DAYS = 3650
MAX_RUNS = 10000


def build_scenario(transactions: pd.DataFrame, customers: pd.DataFrame | None = None, *,
                   customer_delays: dict[str, int] | None = None,
                   invoice_delays: dict[str, int] | None = None,
                   payment_reductions: dict[str, float] | None = None,
                   new_customers: list[dict] | None = None,
                   new_payments: list[dict] | None = None,
                   unexpected_expenses: list[dict] | None = None,
                   hires: list[dict] | None = None) -> pd.DataFrame:
    """Return a modified copy. Manual shifts/reductions are separate from random delays."""
    base = validate_transactions(transactions)
    if customers is None:
        customers = empty_customers()
    ids = set(base.transaction_id.astype(str))
    customer_ids = set(customers.customer_id.astype(str)) if not customers.empty else set()
    new_customer_ids = {}
    if len(new_customers or []) > MAX_ITEMS: raise ValueError("A scenario can add up to 100 customers.")
    for customer in (new_customers or []):
        name = str(customer.get("name", "")).strip()
        if not name or len(name) > 100: raise ValueError("Each new customer needs a name under 100 characters.")
        cid = str(customer.get("customer_id") or stable_customer_id(name))
        if cid in customer_ids or cid in new_customer_ids.values(): raise ValueError("That customer is already in the forecast.")
        new_customer_ids[name.casefold()] = cid
    customer_delays = customer_delays or {}
    invoice_delays = invoice_delays or {}
    payment_reductions = payment_reductions or {}
    if len(customer_delays) + len(invoice_delays) + len(payment_reductions) > MAX_ITEMS:
        raise ValueError("A scenario can include up to 100 payment adjustments.")
    for cid, delay in customer_delays.items():
        if str(cid) not in customer_ids: raise ValueError("Choose a customer from this forecast.")
        _whole_day(delay, "Payment delay")
    for tid, delay in invoice_delays.items():
        if str(tid) not in ids: raise ValueError("Choose an invoice from this forecast.")
        _whole_day(delay, "Payment delay")
    for tid, pct in payment_reductions.items():
        if str(tid) not in ids: raise ValueError("Choose an invoice from this forecast.")
        if not np.isfinite(float(pct)) or not 0 <= float(pct) <= 100:
            raise ValueError("Payment reduction must be between 0% and 100%.")
        if float(base.loc[base.transaction_id.eq(str(tid)), "amount"].iloc[0]) <= 0:
            raise ValueError("Only incoming payments can be reduced.")
    out = base.copy()
    if customer_delays:
        out["day"] += out.customer_id.map({str(k): int(v) for k, v in customer_delays.items()}).fillna(0).astype(int)
    if invoice_delays:
        out["day"] += out.transaction_id.map({str(k): int(v) for k, v in invoice_delays.items()}).fillna(0).astype(int)
    if payment_reductions:
        pct = out.transaction_id.map({str(k): float(v) for k, v in payment_reductions.items()}).fillna(0)
        out["amount"] *= (1 - pct / 100)
    rows: list[dict] = []
    new_payments = [dict(x) for x in (new_payments or [])]
    for item in new_payments:
        name = str(item.get("customer_name", "")).strip()
        if name and name.casefold() in new_customer_ids:
            item["customer_id"] = new_customer_ids[name.casefold()]
        elif name and name.casefold() in {str(x).casefold() for x in customers.name}:
            item["customer_id"] = str(customers.loc[customers.name.astype(str).str.casefold().eq(name.casefold()), "customer_id"].iloc[0])
    for label, items in (("payment", new_payments or []), ("expense", unexpected_expenses or [])):
        if len(items) > MAX_ITEMS: raise ValueError("A scenario can include up to 100 added cash flows.")
        for item in items:
            day = _whole_day(item.get("day"), "Cash-flow day")
            amount = float(item.get("amount", 0))
            if not np.isfinite(amount) or amount <= 0: raise ValueError("Added amounts must be greater than zero.")
            if label == "expense": amount = -amount
            repeat = _whole_day(item.get("repeat_every_days", 0), "Repeat interval")
            rows.append({"transaction_id": str(uuid4()), "customer_id": str(item.get("customer_id", "")),
                         "day": day, "description": str(item.get("description", label.title())).strip() or label.title(),
                         "amount": amount, "repeat_every_days": repeat})
    if new_payments:
        for item in new_payments:
            cid = str(item.get("customer_id", ""))
            if cid and cid not in customer_ids and cid not in new_customer_ids.values():
                raise ValueError("Choose an existing customer, or add that customer to the forecast first.")
    for hire in (hires or []):
        start = _whole_day(hire.get("start_day"), "Employee start day")
        monthly = float(hire.get("monthly_cost", 0))
        count = _whole_day(hire.get("count", 1), "Employee count")
        if not 1 <= count <= 100: raise ValueError("Employee groups must contain 1 to 100 people.")
        if not np.isfinite(monthly) or monthly <= 0 or monthly > 1_000_000:
            raise ValueError("Monthly employee cost must be between $0 and $1,000,000.")
        rows.append({"transaction_id": str(uuid4()), "customer_id": "", "day": start,
                     "description": f"Hiring · {str(hire.get('label','New employee'))[:80]} ({count})",
                     "amount": -monthly * count, "repeat_every_days": 30})
    if rows: out = pd.concat([out, pd.DataFrame(rows)], ignore_index=True)
    return validate_transactions(out)


def compare_scenario(original: pd.DataFrame, scenario: pd.DataFrame, starting_cash: float,
                     days: int, customer_max_delays: dict[str, int], runs: int = 10000,
                     seed: int = 42, confidence: float = .95,
                     additional_customer_delays: dict[str, int] | None = None) -> dict:
    if not 30 <= int(days) <= 365: raise ValueError("Forecast length must be between 30 and 365 days.")
    if not 1 <= int(runs) <= MAX_RUNS: raise ValueError("Simulation runs must be between 1 and 10,000.")
    if not np.isfinite(float(starting_cash)) or starting_cash < 0: raise ValueError("Starting cash must be zero or more.")
    base_path = calculate_cash_balance(original, starting_cash, days)
    scenario_path = calculate_cash_balance(scenario, starting_cash, days)
    base_paths = simulate_cash_paths(original, starting_cash, days, customer_max_delays, runs, seed)
    scenario_delays = dict(customer_max_delays)
    scenario_delays.update(additional_customer_delays or {})
    scenario_paths = simulate_cash_paths(scenario, starting_cash, days, scenario_delays, runs, seed)
    base_min = base_paths.min(axis=1); scen_min = scenario_paths.min(axis=1)
    return {"days": np.arange(days + 1), "original_path": base_path, "scenario_path": scenario_path,
            "original_band": np.percentile(base_paths, [5, 50, 95], axis=0),
            "scenario_band": np.percentile(scenario_paths, [5, 50, 95], axis=0),
            "original_metrics": {**summarize_forecast(base_path), **simulation_metrics(base_min, confidence)},
            "scenario_metrics": {**summarize_forecast(scenario_path), **simulation_metrics(scen_min, confidence)},
            "original_minima": base_min, "scenario_minima": scen_min,
            "runs": runs, "seed": seed, "confidence": confidence}


def rank_expense_risk(transactions: pd.DataFrame, starting_cash: float, days: int,
                      limit: int = 20) -> list[dict]:
    """Rank expected outflows by their deterministic effect on the forecast low and end cash."""
    if not 1 <= int(limit) <= 20: raise ValueError("Expense ranking limit must be between 1 and 20.")
    base=validate_transactions(transactions)
    expenses=base[base.amount < 0].copy().assign(_size=lambda f: f.amount.abs()).nlargest(int(limit),"_size")
    baseline=calculate_cash_balance(base,starting_cash,days)
    rows=[]
    for row in expenses.head(limit).itertuples(index=False):
        without=base[~base.transaction_id.eq(str(row.transaction_id))]
        path=calculate_cash_balance(without,starting_cash,days)
        rows.append({"transaction_id":str(row.transaction_id),"description":str(row.description)[:80],
            "expected_day":int(row.day),"amount":float(row.amount),"repeat_every_days":int(row.repeat_every_days),
            "minimum_cash_if_removed":float(path.min()),
            "minimum_cash_improvement_if_removed":float(path.min()-baseline.min()),
            "ending_cash_if_removed":float(path.iloc[-1]),
            "ending_cash_improvement_if_removed":float(path.iloc[-1]-baseline.iloc[-1])})
    return sorted(rows,key=lambda x:(x["minimum_cash_improvement_if_removed"],x["ending_cash_improvement_if_removed"]),reverse=True)


def _whole_day(value, label):
    try: number = float(value)
    except (TypeError, ValueError): raise ValueError(f"{label} must be a whole number of days.")
    if not np.isfinite(number) or number < 0 or number % 1 or number > MAX_DAYS:
        raise ValueError(f"{label} must be a whole number from 0 to {MAX_DAYS}.")
    return int(number)
