# Financial model and assumptions

This note documents the calculations used by CashPilot. It is intended to make the forecast assumptions reviewable; it is not a validation of any particular business plan.

## Deterministic forecast

Let `B0` be starting cash, and let each in-horizon transaction `j` have amount `a_j` and scheduled day `τ_j`. For each day `t`:

```text
B_t = B_0 + Σ(a_j for all j where τ_j ≤ t)
```

Positive amounts are receipts and negative amounts are outflows. A recurring row expands at its expected day and then every `repeat_every_days` days through the calculation horizon. Transactions are stored independently of the currently selected horizon; changing the horizon does not delete rows.

The deterministic path uses the expected customer payment day and does not apply random delay draws. Its minimum, ending cash, and first shortage day are calculated directly from this path.

## Monte Carlo payment uncertainty

For the main dashboard, CashPilot simulates `N = 10,000` paths with NumPy’s seeded generator (`seed = 42`). For each run `i`, one delay `D_{i,c}` is drawn for each customer `c`:

```text
D_{i,c} ~ DiscreteUniform(0, max_delay_days[c])
```

The endpoints are whole days and inclusive. All invoices for the same customer share the same sampled delay within a run. Delays are drawn independently between customers and runs. A payment shifted beyond day `T` is outside that run’s forecast horizon. Transactions without an assigned customer are not delayed by this mechanism.

At each day, the 5th, 50th, and 95th percentiles are calculated across simulated balances. These are pointwise percentile ranges: each day’s percentiles describe the distribution of balance on that day. They do not estimate uncertainty in model parameters or form a confidence interval for ending cash.

## Risk metrics

For each run, define its minimum cash as:

```text
M_i = min(B_{i,0}, B_{i,1}, …, B_{i,T})
```

The estimated cash shortage probability is the empirical share of runs with a negative minimum:

```text
p̂ = (1/N) Σ 1(M_i < 0)
```

At the 95% modeled coverage target, the additional reserve is:

```text
R_95 = max(0, -Q_0.05(M))
```

This is the amount added to starting cash that offsets the 5th percentile of simulated minimum cash under the configured model. It is conditional on the provided forecast and assumptions; it is not a guarantee against a shortage.

## Scenario comparisons

The scenario builder creates a modified copy of the transaction table. It can combine customer or invoice payment delays, incoming-payment reductions, new customer receipts, unexpected expenses, and recurring employee costs. The source forecast remains unchanged.

Manual adjustments are applied to scenario rows before Monte Carlo draws. Customer uncertainty is then simulated separately. Scenario comparisons currently use 2,000 paths with seed `42`, while the main dashboard uses 10,000 paths. Hiring costs repeat every 30 days from the configured start day; this is a modeling convention, not a payroll calendar.

Implementation references: [`model.py`](../cashflow_app/model.py) and [`scenarios.py`](../cashflow_app/scenarios.py).
