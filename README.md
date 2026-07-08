# Bermudan Asian Option Pricing

Pricing a Bermudan-style, arithmetic-average Asian call by Monte Carlo, with a concrete measure of how accurate the price is.

An Asian option pays off on the *average* price of the underlying rather than its final price, and a Bermudan option can be exercised early on a fixed schedule of dates. Together these features rule out a closed-form price, so it has to be computed numerically. The tricky part is that a plain Monte Carlo estimate for an early-exercise option never tells you how far off it is. This project fixes that by computing two numbers that squeeze the true price from both sides.

## Approach

| Component | Method | Role |
|---|---|---|
| Simulation | Geometric Brownian motion with antithetic variates | Variance-reduced sample paths |
| Lower bound | Longstaff-Schwartz least-squares Monte Carlo | Value of an approximate exercise rule |
| Variance reduction | Geometric-average control variate | Sharpens the lower-bound estimate |
| Upper bound | Andersen-Broadie dual martingale | Value of the dual problem |

The true price always lies between the lower and upper bound, so the gap between them is a direct measure of the remaining numerical error.

On the default parameters (S0 = 100, K = 70, r = 15%, sigma = 15%, 1 year, 50 steps, exercise every 10 steps, 20,000 paths), the control variate cuts the estimator variance from about 64 to about 2 (correlation 0.98 with the arithmetic payoff), and the price is bracketed in roughly [32.97, 33.92].

## Files

| File | Contents |
|---|---|
| `toolbox.py` | The pricing engine: path simulation, running averages, the geometric-Asian closed form, the Longstaff-Schwartz lower bound with control variate, and the Andersen-Broadie upper bound. |
| `Bermudan Asian Option Pricer.ipynb` | The walkthrough: imports the toolbox, runs each step, and shows the diagnostics and results. |

## Running it

```bash
pip install -r requirements.txt
jupyter lab   # then open the notebook and run all cells
```

## License

Released under the [MIT License](LICENSE).
