# seir_fit_jhu_us.py
# ----------------------------------------
# Fit SEIR model to JHU US confirmed cases (county-level)
# Place the JHU CSV files in the same directory as this script.
# Files expected:
#   - time_series_covid19_confirmed_US.csv
# Optional (not required for fitting): time_series_covid19_deaths_US.csv
# ----------------------------------------

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# User settings: change these
# -----------------------------
CONFIRMED_CSV = "time_series_covid19_confirmed_US.csv"
# If you want to use global data, set a different filename and adapt selection logic.

# Choose the county and state you want to model (example: New York County, New York)
TARGET_STATE = "New York"      # Province_State column
TARGET_COUNTY = "New York"     # Admin2 column (county)
FIT_DAYS = 120                 # how many initial days to use for fitting (tweak if needed)
# -----------------------------

# -----------------------------
# 1) Load JHU US confirmed CSV
# -----------------------------
print("Loading confirmed cases:", CONFIRMED_CSV)
df_confirmed = pd.read_csv(CONFIRMED_CSV, dtype={'FIPS': str})
# The JHU US CSV has many columns: UID, iso2, iso3, code3, FIPS, Admin2, Province_State, Country_Region, Lat, Long_, Combined_Key, <dates...>

# Build the combined key or use Admin2 + Province_State to filter
# Filter for the selected county/state
sel = (df_confirmed['Province_State'] == TARGET_STATE) & (df_confirmed['Admin2'] == TARGET_COUNTY)
if not sel.any():
    print("Warning: specified county/state not found. Available sample rows (first 10):")
    print(df_confirmed[['Admin2', 'Province_State', 'Combined_Key']].head(10))
    raise SystemExit("Specified TARGET_COUNTY/TARGET_STATE not found in dataset. Edit variables and re-run.")

row = df_confirmed[sel].iloc[0]
# Dates start at column index where the first date appears; JHU US files usually have date columns from column index ~11
date_cols = df_confirmed.columns[11:]
# Extract cumulative confirmed time series as integers
cum_confirmed = row[date_cols].astype(int).to_numpy()
dates = pd.to_datetime(date_cols)
days = np.arange(len(cum_confirmed))

print(f"Selected region: {row['Combined_Key']}")
print(f"Time series length: {len(cum_confirmed)} days, from {dates[0].date()} to {dates[-1].date()}")

# Trim leading zeros (optional): keep from first non-zero cumulative confirmed
first_nonzero = np.argmax(cum_confirmed > 0)
cum_confirmed = cum_confirmed[first_nonzero:]
dates = dates[first_nonzero:]
days = np.arange(len(cum_confirmed))

# Get an approximate population for the county if available (JHU US file doesn't include population)
# Option: approximate N from max cumulative * factor (or supply N manually)
# Here we'll set N = max(cum_confirmed) * 20 as a heuristic unless user provides an explicit N.
max_confirmed = cum_confirmed.max()
N_estimate = int(max_confirmed * 20) if max_confirmed > 0 else 100000
print(f"Using approximate population N = {N_estimate} (heuristic). If you have actual population, replace N_estimate with it.")

# -----------------------------
# 2) SEIR model definition
# -----------------------------
def seir_ode(y, t, N, beta, sigma, gamma):
    S, E, I, R = y
    dSdt = -beta * S * I / N
    dEdt = beta * S * I / N - sigma * E
    dIdt = sigma * E - gamma * I
    dRdt = gamma * I
    return dSdt, dEdt, dIdt, dRdt

def run_seir(t, N, beta, sigma, gamma, I0=1, E0=0, R0=0):
    # returns arrays (S, E, I, R)
    S0 = N - I0 - E0 - R0
    y0 = (S0, E0, I0, R0)
    ret = odeint(seir_ode, y0, t, args=(N, beta, sigma, gamma))
    S, E, I, R = ret.T
    return S, E, I, R

# We'll fit cumulative incidence = I + R to cumulative_confirmed from JHU
def seir_cumulative_model(t_vals, beta, sigma, gamma, N=N_estimate, I0=1):
    # wrapper for curve_fit: returns cumulative incidence at times t_vals
    t = np.array(t_vals)
    S, E, I, R = run_seir(t, N=N, beta=beta, sigma=sigma, gamma=gamma, I0=I0)
    cum_incidence = I + R  # cumulative observed-like quantity
    return cum_incidence

# -----------------------------
# 3) Prepare data for fitting
# -----------------------------
# Fit to the first FIT_DAYS (or less if not available)
fit_len = min(FIT_DAYS, len(days))
t_fit = days[:fit_len]
y_fit = cum_confirmed[:fit_len]

# If the initial count is large, set I0 to a small value relative to initial observed
I0_guess = max(int(y_fit[0]), 1)

print(f"Fitting SEIR to first {fit_len} days (initial cases used for fit: {y_fit[0]}).")

# -----------------------------
# 4) Parameter fitting using curve_fit
# -----------------------------
# initial guesses for beta, sigma, gamma
# beta: transmission rate; sigma: 1/incubation (~1/5); gamma: 1/infectious_period (~1/10)
p0 = [0.4, 1/5.2, 1/10]  # initial guess
# Optional: parameter bounds (beta>0, sigma>0, gamma>0); give reasonable upper bounds too
bounds = ([0.0001, 1/14, 1/21], [3.0, 1/2, 1/2])  # tweak as needed

print("Starting parameter fit... this can take a while depending on fit_len and machine speed.")
try:
    params, pcov = curve_fit(
        lambda t, beta, sigma, gamma: seir_cumulative_model(t, beta, sigma, gamma, N=N_estimate, I0=I0_guess),
        t_fit,
        y_fit,
        p0=p0,
        bounds=bounds,
        maxfev=10000
    )
except RuntimeError as e:
    print("curve_fit failed to converge. Try changing p0, bounds, or FIT_DAYS. Error:", e)
    raise

beta_fit, sigma_fit, gamma_fit = params
print("Fitted parameters:")
print(f"  beta  = {beta_fit:.5f}")
print(f"  sigma = {sigma_fit:.5f} (1/incubation days -> incubation ~ {1/sigma_fit:.2f} days)")
print(f"  gamma = {gamma_fit:.5f} (1/infectious days -> infectious period ~ {1/gamma_fit:.2f} days)")
R0_est = beta_fit / gamma_fit if gamma_fit > 0 else np.nan
print(f"  R0 (approx) = {R0_est:.3f}")

# -----------------------------
# 5) Run model over full available time & plot
# -----------------------------
t_full = np.arange(len(cum_confirmed))  # full range of data
S, E, I, R = run_seir(t_full, N=N_estimate, beta=beta_fit, sigma=sigma_fit, gamma=gamma_fit, I0=I0_guess)
cum_model = I + R

# Calculate RMSE on fit period
rmse_fit = np.sqrt(np.mean((cum_model[:fit_len] - cum_confirmed[:fit_len])**2))
print(f"RMSE on fit period ({fit_len} days): {rmse_fit:.2f}")

# Plot cumulative confirmed vs model cumulative incidence
plt.figure(figsize=(10,6))
plt.plot(dates, cum_confirmed, 'o', markersize=4, label='JHU cumulative confirmed', alpha=0.6, color='red')
plt.plot(dates, cum_model, '-', label='SEIR cumulative (I+R) model', linewidth=2, color='blue')
plt.axvline(dates[fit_len-1], color='gray', linestyle='--', label=f'fit cutoff (day {fit_len})')
plt.xlabel('Date')
plt.ylabel('Cumulative confirmed (cases)')
plt.title(f"SEIR fit for {row['Combined_Key']}\nFitted β={beta_fit:.3f}, σ={sigma_fit:.3f}, γ={gamma_fit:.3f}, R0={R0_est:.2f}")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Plot active infected (I) vs time (model)
plt.figure(figsize=(10,6))
plt.plot(dates, I, '-', label='Model Infectious (I)', color='orange')
# We do not have active infected from JHU to compare directly, but I is useful to see peak timing
plt.xlabel('Date')
plt.ylabel('Infectious (model estimate)')
plt.title(f"Model Infectious (I) — {row['Combined_Key']}")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.show()

# -----------------------------
# 6) Sensitivity / scenario examples
# -----------------------------
# Example: simulate a 30% reduction in beta (lockdown)
beta_lockdown = beta_fit * 0.7
S_ld, E_ld, I_ld, R_ld = run_seir(t_full, N=N_estimate, beta=beta_lockdown, sigma=sigma_fit, gamma=gamma_fit, I0=I0_guess)
cum_ld = I_ld + R_ld

plt.figure(figsize=(10,6))
plt.plot(dates, cum_model, '-', label='Base SEIR (I+R)', color='blue')
plt.plot(dates, cum_ld, '--', label='Lockdown 30% reduction in β', color='green')
plt.plot(dates, cum_confirmed, 'o', label='JHU cumulative confirmed', color='red', alpha=0.5)
plt.xlabel('Date')
plt.ylabel('Cumulative cases')
plt.title('Scenario: 30% reduction in transmission (β)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------------
# 7) Save fitted params to file (optional)
# -----------------------------
out = {
    'region': row['Combined_Key'],
    'N_used': N_estimate,
    'I0_used': I0_guess,
    'beta': beta_fit,
    'sigma': sigma_fit,
    'gamma': gamma_fit,
    'R0': R0_est,
    'fit_days': fit_len,
    'rmse_fit': rmse_fit
}
params_df = pd.DataFrame([out])
params_df.to_csv("seir_fitted_params.csv", index=False)
print("Saved fitted parameters to seir_fitted_params.csv")

# End of script
