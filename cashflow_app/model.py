"""Customizable cash forecasting and Monte Carlo calculations."""
from __future__ import annotations

from uuid import NAMESPACE_URL, uuid4, uuid5

import numpy as np
import pandas as pd

TRANSACTION_COLUMNS = ["transaction_id", "customer_id", "day", "description", "amount", "repeat_every_days"]
CUSTOMER_COLUMNS = ["customer_id", "name", "max_delay_days"]


def empty_transactions() -> pd.DataFrame:
    return pd.DataFrame({
        "transaction_id": pd.Series(dtype="str"), "customer_id": pd.Series(dtype="str"),
        "day": pd.Series(dtype="int64"), "description": pd.Series(dtype="str"),
        "amount": pd.Series(dtype="float64"), "repeat_every_days": pd.Series(dtype="int64")
    })


def empty_customers() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": pd.Series(dtype="str"), "name": pd.Series(dtype="str"),
        "max_delay_days": pd.Series(dtype="int64")
    })


def stable_customer_id(name: str) -> str:
    normalized = " ".join(str(name).strip().casefold().split())
    return str(uuid5(NAMESPACE_URL, f"cashpilot/customer/{normalized}"))


def ensure_customer(customers: pd.DataFrame, name: str) -> tuple[pd.DataFrame, str]:
    label = str(name).strip()
    if not label:
        raise ValueError("Enter a customer name.")
    cid = stable_customer_id(label)
    if customers is None or customers.empty:
        customers = empty_customers()
    if not customers.customer_id.eq(cid).any():
        customers = pd.concat([customers, pd.DataFrame([{
            "customer_id": cid, "name": label, "max_delay_days": 0
        }])], ignore_index=True)
    return customers.reset_index(drop=True), cid


def validate_transactions(transactions: pd.DataFrame, forecast_days: int | None = None) -> pd.DataFrame:
    """Validate stored transactions without clipping them to a selected horizon."""
    if transactions is None:
        return empty_transactions()
    if not isinstance(transactions, pd.DataFrame):
        raise ValueError("Transactions must be a table of rows.")
    if transactions.empty:
        return empty_transactions()
    data = transactions.copy()
    aliases = {
        "day": ["day", "forecast day", "days from today", "payment day"],
        "description": ["description", "memo", "transaction", "item"],
        "amount": ["amount", "cash flow", "value", "transaction amount"],
    }
    normalized_columns = {str(c).strip().casefold(): c for c in data.columns}
    for required, names in aliases.items():
        if required not in data.columns:
            source = next((normalized_columns[n] for n in names if n in normalized_columns), None)
            if source is not None:
                data[required] = data[source]
    missing = {"day", "description", "amount"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}.")
    data["day"] = pd.to_numeric(data["day"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    if data["day"].isna().any():
        raise ValueError("Every transaction needs a numeric payment day.")
    if data["amount"].isna().any() or not np.isfinite(data["amount"].to_numpy(dtype=float)).all():
        raise ValueError("Every transaction needs a finite numeric amount.")
    if ((data["day"] < 0) | (data["day"] % 1 != 0)).any():
        raise ValueError("Payment days must be whole numbers from day 0 onward.")
    data["day"] = data["day"].astype(int)
    data["description"] = data["description"].fillna("").astype(str).str.strip()
    if data["description"].eq("").any():
        raise ValueError("Add a description to every transaction.")
    if "customer_id" not in data:
        data["customer_id"] = ""
    data["customer_id"] = data["customer_id"].fillna("").astype(str)
    if "repeat_every_days" not in data:
        data["repeat_every_days"] = 0
    original_interval = data["repeat_every_days"]
    numeric_interval = pd.to_numeric(original_interval, errors="coerce")
    invalid_interval = numeric_interval.isna() & original_interval.notna() & original_interval.astype(str).str.strip().ne("")
    if invalid_interval.any():
        raise ValueError("Repeat interval must be a whole number of days or blank for a one-time transaction.")
    data["repeat_every_days"] = numeric_interval.fillna(0)
    if ((data["repeat_every_days"] < 0) | (data["repeat_every_days"] % 1 != 0)).any():
        raise ValueError("Repeat interval must be zero (one-time) or a positive whole number of days.")
    data["repeat_every_days"] = data["repeat_every_days"].astype(int)
    if "transaction_id" not in data:
        data["transaction_id"] = ""
    data["transaction_id"] = data["transaction_id"].fillna("").astype(str)
    for idx in data.index[data["transaction_id"].str.strip().eq("")]:
        signature = f"{idx}|{int(data.at[idx,'day'])}|{data.at[idx,'description']}|{data.at[idx,'amount']}|{data.at[idx,'customer_id']}"
        data.at[idx, "transaction_id"] = str(uuid5(NAMESPACE_URL, f"cashpilot/transaction/{signature}"))
    if data["transaction_id"].duplicated().any():
        raise ValueError("Transaction IDs must be unique. Remove duplicate IDs or import the file as a replacement.")
    return data[TRANSACTION_COLUMNS].sort_values(["day", "transaction_id"]).reset_index(drop=True)


def normalize_import(raw: pd.DataFrame, mapping: dict[str, str | None],
                     customers: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw is None or raw.empty:
        raise ValueError("The CSV has no transaction rows. Add future cash flows, then upload it again.")
    for required in ("day", "description", "amount"):
        if not mapping.get(required):
            raise ValueError(f"Map a CSV column to {required}.")
    mapped = pd.DataFrame({
        target: raw[source] for target, source in mapping.items()
        if source and source in raw.columns and target not in ("customer",)
    })
    if customers is None or customers.empty:
        customers = empty_customers()
    customer_col = mapping.get("customer")
    new_customer_ids = []
    for _, row in mapped.iterrows():
        customer_name = str(raw.iloc[len(new_customer_ids)][customer_col]).strip() if customer_col and pd.notna(raw.iloc[len(new_customer_ids)][customer_col]) else ""
        if not customer_name and pd.to_numeric(pd.Series([row["amount"]]), errors="coerce").iloc[0] > 0:
            customer_name = str(row["description"]).strip()
        if customer_name:
            customers, cid = ensure_customer(customers, customer_name)
            new_customer_ids.append(cid)
        else:
            new_customer_ids.append("")
    mapped["customer_id"] = new_customer_ids
    if mapping.get("repeat_every_days") and mapping["repeat_every_days"] in raw.columns:
        mapped["repeat_every_days"] = raw[mapping["repeat_every_days"]].to_numpy()
    if mapping.get("transaction_id") and mapping["transaction_id"] in raw.columns:
        mapped["transaction_id"] = raw[mapping["transaction_id"]].to_numpy()
    return validate_transactions(mapped), customers.reset_index(drop=True)


def example_transactions(forecast_days: int = 90) -> pd.DataFrame:
    rows = []
    for name, day, amount in [("Northwind Studio", 7, 18000), ("Juniper Works", 35, 22000), ("Harbor Supply", 63, 22000)]:
        rows.append({
            "customer_id": stable_customer_id(name), "day": day, "description": f"{name} invoice",
            "amount": amount, "repeat_every_days": 0,
            "transaction_id": str(uuid5(NAMESPACE_URL, f"demo/{name}")),
        })
    rows += [
        {"customer_id": "", "day": 14, "description": "Payroll", "amount": -8000,
         "repeat_every_days": 14, "transaction_id": str(uuid5(NAMESPACE_URL, "demo/payroll"))},
        {"customer_id": "", "day": 1, "description": "Rent and software", "amount": -2500,
         "repeat_every_days": 30, "transaction_id": str(uuid5(NAMESPACE_URL, "demo/rent"))},
    ]
    return validate_transactions(pd.DataFrame(rows))


def expand_transactions(transactions: pd.DataFrame, through_day: int) -> pd.DataFrame:
    """Expand recurring transaction templates through an inclusive horizon."""
    data = validate_transactions(transactions)
    rows = []
    for row in data.itertuples(index=False):
        interval = int(row.repeat_every_days)
        if interval > 0:
            count = max(0, (through_day - int(row.day)) // interval + 1)
            for occurrence in range(count):
                day = int(row.day) + occurrence * interval
                rows.append({
                    "transaction_id": f"{row.transaction_id}:{day}", "customer_id": row.customer_id,
                    "day": day, "description": row.description, "amount": float(row.amount),
                    "repeat_every_days": 0,
                })
        elif int(row.day) <= through_day:
            rows.append({
                "transaction_id": row.transaction_id, "customer_id": row.customer_id,
                "day": int(row.day), "description": row.description, "amount": float(row.amount),
                "repeat_every_days": 0,
            })
    return pd.DataFrame(rows, columns=TRANSACTION_COLUMNS)


def _apply_delays(expanded: pd.DataFrame, customer_delays: dict[str, int] | None) -> pd.DataFrame:
    result = expanded.copy()
    if customer_delays:
        for cid, delay in customer_delays.items():
            result.loc[result.customer_id.eq(str(cid)), "day"] += int(delay)
    return result


def calculate_cash_balance(transactions: pd.DataFrame, starting_cash: float, days: int,
                           customer_delays: dict[str, int] | None = None) -> pd.Series:
    """Calculate daily closing cash, applying delays before horizon filtering."""
    max_delay = max((int(v) for v in (customer_delays or {}).values()), default=0)
    expanded = expand_transactions(transactions, days + max_delay)
    expanded = _apply_delays(expanded, customer_delays)
    in_horizon = expanded[(expanded.day >= 0) & (expanded.day <= days)]
    changes = in_horizon.groupby("day").amount.sum().reindex(range(days + 1), fill_value=0)
    balance = float(starting_cash) + changes.cumsum()
    balance.name = "Cash balance"
    return balance


def summarize_forecast(balance: pd.Series) -> dict:
    minimum = float(balance.min())
    shortage_days = balance[balance < 0]
    return {
        "Minimum cash": minimum,
        "Day of minimum": int(balance.idxmin()),
        "First shortage day": int(shortage_days.index[0]) if not shortage_days.empty else None,
        "Cash to cover deterministic shortage": max(0.0, -minimum),
        "Ending cash": float(balance.iloc[-1]),
    }


def apply_scenario(transactions: pd.DataFrame, days: int, customer_delays: dict[str, int],
                   hire: bool, hire_start_day: int, monthly_employee_cost: float) -> pd.DataFrame:
    """Stage 1 compatibility; hiring adds a single recurring cost template."""
    scenario = validate_transactions(transactions)
    if hire and monthly_employee_cost > 0:
        hire_row = {
            "transaction_id": str(uuid4()), "customer_id": "", "day": int(hire_start_day),
            "description": "New employee", "amount": -float(monthly_employee_cost),
            "repeat_every_days": 30,
        }
        scenario = pd.concat([scenario, pd.DataFrame([hire_row])], ignore_index=True)
    return scenario


def simulate_cash_paths(transactions: pd.DataFrame, starting_cash: float, days: int,
                        customer_max_delays: dict[str, int], runs: int = 10_000,
                        seed: int = 42) -> np.ndarray:
    """Return each simulated daily path, drawing one delay per customer per run."""
    customers = list(customer_max_delays)
    rng = np.random.default_rng(seed)
    draws = np.empty((runs, len(customers)), dtype=np.int64)
    for run in range(runs):
        for idx, cid in enumerate(customers):
            draws[run, idx] = rng.integers(0, int(customer_max_delays[cid]) + 1)
    max_delay = max((int(v) for v in customer_max_delays.values()), default=0)
    expanded = expand_transactions(transactions, days + max_delay)
    daily = np.zeros((runs, days + 1), dtype=float)
    run_indexes = np.arange(runs)
    customer_indexes = {cid: idx for idx, cid in enumerate(customers)}
    for row in expanded.itertuples(index=False):
        if row.customer_id in customer_indexes:
            payment_days = int(row.day) + draws[:, customer_indexes[row.customer_id]]
            valid = payment_days <= days
            np.add.at(daily, (run_indexes[valid], payment_days[valid]), float(row.amount))
        elif int(row.day) <= days:
            daily[:, int(row.day)] += float(row.amount)
    return float(starting_cash) + np.cumsum(daily, axis=1)


def simulate_minimum_balances(transactions: pd.DataFrame, starting_cash: float, days: int,
                              customer_max_delays: dict[str, int], runs: int = 10_000,
                              seed: int = 42) -> np.ndarray:
    return simulate_cash_paths(transactions, starting_cash, days, customer_max_delays, runs, seed).min(axis=1)


def simulation_metrics(minima: np.ndarray, confidence: float = 0.95) -> dict:
    return {
        "Probability of cash shortage": float(np.mean(minima < 0)) if len(minima) else 0.0,
        "Worst simulated minimum": float(np.min(minima)) if len(minima) else 0.0,
        "Reserve": max(0.0, -float(np.percentile(minima, (1 - confidence) * 100))) if len(minima) else 0.0,
        "Confidence level": confidence,
    }

