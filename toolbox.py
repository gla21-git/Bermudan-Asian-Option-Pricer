"""
toolbox.py -- Monte Carlo pricing engine for a Bermudan arithmetic-average Asian call.

The functions are grouped by role:

Simulation
    simulate_paths_antithetic     GBM asset paths with antithetic variates
    compute_running_average       running arithmetic average of each path
    geometric_average_path        running geometric average of each path

Payoffs / benchmarks
    bermudan_asian_payoff         intrinsic call payoff on the exercise grid
    geometric_asian_price         closed-form discrete geometric-Asian call

Pricing
    longstaff_schwarz_cv          LSM lower bound + geometric control variate
    andersen_broadie_upper_bound  dual-martingale upper bound
"""

import numpy as np
from scipy.stats import norm


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def simulate_paths_antithetic(S0, r, sigma, T, n_steps, n_paths):
    """Simulate GBM asset paths using antithetic variates for variance reduction."""
    dt = T / n_steps
    half_paths = n_paths // 2

    Z = np.random.normal(size=(half_paths, n_steps))
    Z_full = np.vstack((Z, -Z))            # antithetic shocks

    S = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    for t in range(1, n_steps + 1):
        S[:, t] = S[:, t - 1] * np.exp(
            (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z_full[:, t - 1]
        )
    return S


def compute_running_average(paths):
    """Running arithmetic average of each path over steps 1..t (spot excluded).

    Returns an array where column j holds the mean of S[:, 1 .. j+1].
    """
    return np.cumsum(paths[:, 1:], axis=1) / np.arange(1, paths.shape[1])


def geometric_average_path(paths):
    """Running geometric average of each path over steps 1..t (spot excluded).

    Returns an array where column j holds the geometric mean of S[:, 1 .. j+1].
    """
    log_prices = np.log(paths[:, 1:])
    cumulative_mean = np.cumsum(log_prices, axis=1) / np.arange(1, log_prices.shape[1] + 1)
    return np.exp(cumulative_mean)


# --------------------------------------------------------------------------- #
# Payoffs / benchmarks
# --------------------------------------------------------------------------- #
def bermudan_asian_payoff(asian_avg, K, exercise_dates):
    """Intrinsic call payoff max(average - K, 0) on the Bermudan exercise dates."""
    return np.maximum(asian_avg[:, exercise_dates - 1] - K, 0)


def geometric_asian_price(S0, K, r, sigma, T, n):
    """
    Closed-form price of a *discrete* geometric-average Asian call.

    The average is taken over n equally spaced monitoring dates
    t_i = i * T / n for i = 1..n (the spot S0 is NOT part of the average),
    which is exactly the convention used by ``geometric_average_path``.
    Because log(G) is normal under GBM, the price has a Black-Scholes form
    with an adjusted drift and volatility.
    """
    sigma_hat = sigma * np.sqrt((n + 1) * (2 * n + 1) / (6 * n ** 2))
    mu_hat = (r - sigma ** 2 / 2) * (n + 1) / (2 * n) + sigma_hat ** 2 / 2

    d1 = (np.log(S0 / K) + (mu_hat + sigma_hat ** 2 / 2) * T) / (sigma_hat * np.sqrt(T))
    d2 = d1 - sigma_hat * np.sqrt(T)

    price = np.exp(-r * T) * (S0 * np.exp(mu_hat * T) * norm.cdf(d1) - K * norm.cdf(d2))

    return price


# --------------------------------------------------------------------------- #
# Pricing
# --------------------------------------------------------------------------- #
def longstaff_schwarz_cv(paths, asian_avg, exercise_dates, K, r, dt,
                         G_path, S0, sigma):
    """
    Longstaff-Schwartz lower bound for a Bermudan Asian call, combined with a
    geometric-average control variate for variance reduction.

    Index conventions (0-based columns, must match path generation):
        asian_avg[:, j] = arithmetic mean of S[:, 1 .. j+1]
                          (so asian_avg[:, d-1] = average through step d)
        G_path[:, j]    = geometric mean of S[:, 1 .. j+1]
        exercise_dates  = 1-based step indices, e.g. [10, 20, 30, 40, 50]
    """
    n_paths = paths.shape[0]
    n_ex    = len(exercise_dates)
    T_final = exercise_dates[-1]
    payoff        = np.maximum(asian_avg[:, exercise_dates - 1] - K, 0)
    cashflows     = payoff[:, -1].copy()
    exercise_time = np.full(n_paths, exercise_dates[-1])
    reg_coeffs    = {}

    for t in range(n_ex - 2, -1, -1):

        exercise            = payoff[:, t]
        discounted_cashflow = cashflows * np.exp(
            -r * (exercise_time - exercise_dates[t]) * dt
        )

        itm = exercise > 0
        X   = asian_avg[itm, exercise_dates[t] - 1]
        Y   = discounted_cashflow[itm]

        if X.size > 0:
            A        = np.vstack([np.ones_like(X), X, X**2]).T
            beta_reg = np.linalg.lstsq(A, Y, rcond=None)[0]

            reg_coeffs[t] = beta_reg
            continuation  = A @ beta_reg

            exercise_now     = exercise[itm] > continuation
            idx              = np.where(itm)[0]
            exercise_indices = idx[exercise_now]

            cashflows[exercise_indices]     = exercise[exercise_indices]
            exercise_time[exercise_indices] = exercise_dates[t]

    discounted = cashflows * np.exp(-r * exercise_time * dt)
    geo_payoff_cv = np.exp(-r * T_final * dt) * np.maximum(
        G_path[:, T_final - 1] - K, 0
    )
    EY_cv = geometric_asian_price(S0, K, r, sigma, T_final * dt, T_final)
    mid     = n_paths // 2
    beta_cv = (np.cov(discounted[:mid], geo_payoff_cv[:mid])[0, 1]
               / np.var(geo_payoff_cv[:mid]))

    discounted_cv = discounted - beta_cv * (geo_payoff_cv - EY_cv)

    price_naive = np.mean(discounted)
    price_cv    = np.mean(discounted_cv)

    return (price_naive, price_cv, beta_cv,
            discounted, discounted_cv,
            exercise_time, geo_payoff_cv,
            reg_coeffs)


def andersen_broadie_upper_bound(S0, K, r, sigma, dt, exercise_dates,
                                 reg_coeffs, n_outer=2000, n_inner=500):

    n_ex    = len(exercise_dates)
    T_final = exercise_dates[-1]   # last exercise step index

    half    = n_outer // 2
    n_outer = 2 * half             # enforce even

    Z_out = np.random.normal(size=(half, T_final))
    Z_out = np.vstack([Z_out, -Z_out])            # antithetic

    S_out   = np.zeros((n_outer, T_final + 1))
    avg_out = np.zeros((n_outer, T_final + 1))    # running arithmetic average
    S_out[:, 0] = S0

    for step in range(1, T_final + 1):
        S_out[:, step] = S_out[:, step - 1] * np.exp(
            (r - 0.5 * sigma**2) * dt
            + sigma * np.sqrt(dt) * Z_out[:, step - 1]
        )
        avg_out[:, step] = (
            avg_out[:, step - 1] * (step - 1) + S_out[:, step]
        ) / step

    def lsm_value(avg_vals, t_idx):

        intrinsic = np.maximum(avg_vals - K, 0.0)

        if t_idx == n_ex - 1:
            # Final exercise date: no continuation
            return intrinsic.copy()

        if t_idx not in reg_coeffs:
            # No regression stored for this date (e.g. no ITM paths)
            return intrinsic.copy()

        A    = np.vstack([np.ones_like(avg_vals), avg_vals, avg_vals**2]).T
        cont = np.maximum(A @ reg_coeffs[t_idx], 0.0)   # clamp to >= 0

        # Exercise if ITM and intrinsic > continuation; hold otherwise
        return np.where(intrinsic > 0.0, np.maximum(intrinsic, cont), cont)

    M_running = np.zeros(n_outer)   # M_0 = 0
    max_val   = np.zeros(n_outer)   # will hold max_{k} over all exercise dates

    for t_idx in range(n_ex):
        t         = exercise_dates[t_idx]
        intrinsic = np.maximum(avg_out[:, t] - K, 0.0)

        # ---- Apply max with M_k (accumulated so far) -------------------- #
        disc_payoff = np.exp(-r * t * dt) * intrinsic
        max_val = np.maximum(max_val, disc_payoff - M_running)

        # ---- Compute martingale increment to the NEXT exercise date ----- #
        if t_idx < n_ex - 1:
            t_next = exercise_dates[t_idx + 1]
            n_gap  = t_next - t                # steps between the two dates

            # Current outer-path values (starting point for inner branches)
            S_prev   = S_out[:, t]             # shape: (n_outer,)
            avg_prev = avg_out[:, t]           # shape: (n_outer,)

            # V_{k+1} on each outer path (the thing whose expectation we estimate)
            V_next_outer = lsm_value(avg_out[:, t_next], t_idx + 1)

            # ---- Inner simulation: branch n_inner sub-paths ------------- #
            # Z_inn[i, j, s] = shock for outer path i, inner path j, step s
            half_in = n_inner // 2
            n_in    = 2 * half_in
            Z_half  = np.random.normal(size=(n_outer, half_in, n_gap))
            Z_inn   = np.concatenate([Z_half, -Z_half], axis=1)
            S_inn   = np.tile(S_prev[:, None],   (1, n_in))
            avg_inn = np.tile(avg_prev[:, None], (1, n_in))

            for step in range(n_gap):
                global_step = t + step + 1
                S_inn = S_inn * np.exp(
                    (r - 0.5 * sigma**2) * dt
                    + sigma * np.sqrt(dt) * Z_inn[:, :, step]
                )
                avg_inn = (avg_inn * (global_step - 1) + S_inn) / global_step

            # V_{k+1} for all inner paths -> shape (n_outer, n_inner)
            flat_V       = lsm_value(avg_inn.reshape(-1), t_idx + 1)
            V_next_inn   = flat_V.reshape(n_outer, n_in)

            # E-hat[e^{-r t_{k+1}} V_{k+1} | F_{t_k}]  (conditional expectation)
            EV_next = np.exp(-r * t_next * dt) * V_next_inn.mean(axis=1)

            # Martingale increment:  e^{-r t_{k+1}} V_{k+1}(outer)  -  E-hat[.]
            M_running += np.exp(-r * t_next * dt) * V_next_outer - EV_next

    upper    = np.mean(max_val)
    upper_se = np.std(max_val, ddof=1) / np.sqrt(n_outer)

    return upper, upper_se
