"""Task 1: sample size estimation. Run: py -3.12 task1.py.

Methods: Tutorial 2 (power simulation); Tutorials 3-4 (GLM fitting);
Section 2.6 of the lecture notes (likelihood-ratio tests).
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning


# Model and simulation: n is the number of participants per arm.
SEED = 20261125
N_GRID = np.arange(100, 601, 50)
R_GRID = 10000
R_NULL = 5000
ALPHA = 0.05
TARGET_POWER = 0.80
BETA0 = logit(0.35)
BETA1 = np.log(1.6)
BETA2 = logit(0.75) - logit(0.35)
CRITICAL = stats.chi2.ppf(1 - ALPHA, df=1)
NORMAL_975 = stats.norm.ppf(0.975)
OUTPUT_DIR = Path(__file__).resolve().parent / "task1_output"


def fit_binomial(y, X):
    # Stop on a failed fit rather than omit a simulated trial.
    with warnings.catch_warnings():
        warnings.simplefilter("error", PerfectSeparationWarning)
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    if not fit.converged or not np.isfinite(fit.params).all():
        raise RuntimeError("Binomial GLM fit failed.")
    return fit


def simulate_trials(n, repetitions, beta1, rng):
    # x=1: treatment; x=0: active control. Equal numbers in each arm.
    x = np.repeat([0.0, 1.0], n)
    ones = np.ones(2 * n)
    X_unadjusted = np.column_stack([ones, x])
    X_intercept = ones[:, None]
    rejections = np.zeros(2, dtype=int)

    for _ in range(repetitions):
        # Generate each profile (z=1: B), then its response.
        z = rng.binomial(1, 0.5, size=2 * n)
        p = expit(BETA0 + beta1 * x + BETA2 * z)
        y = rng.binomial(1, p)

        # Fit both analyses to the same simulated trial.
        adjusted = fit_binomial(y, np.column_stack([ones, x, z]))
        profile_only = fit_binomial(y, np.column_stack([ones, z]))
        unadjusted = fit_binomial(y, X_unadjusted)
        intercept_only = fit_binomial(y, X_intercept)

        T_adjusted = 2 * (adjusted.llf - profile_only.llf)
        T_unadjusted = 2 * (unadjusted.llf - intercept_only.llf)
        rejections += [T_adjusted > CRITICAL, T_unadjusted > CRITICAL]

    return rejections


def make_figure(power_table, recommended_n):
    # Figure 1: power curves and 95% Monte Carlo intervals.
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.6, 3.25), layout="constrained")
    for model, colour, marker in [("Adjusted", "#2166ac", "o"),
                                  ("Unadjusted", "#b35806", "s")]:
        d = power_table[power_table["model"] == model]
        ax.plot(d["n_per_arm"], d["power"], color=colour, marker=marker,
                markersize=4, linewidth=1.5, label=model)
        ax.fill_between(d["n_per_arm"], d["mc_lower"], d["mc_upper"],
                        color=colour, alpha=0.15, linewidth=0)
    ax.axhline(TARGET_POWER, color="0.35", linestyle="--", linewidth=1)
    ax.text(N_GRID[0] + 5, TARGET_POWER + 0.025, "80% power", color="0.3")
    ax.axvline(recommended_n, color="0.5", linestyle=":", linewidth=1)
    ax.text(recommended_n + 7, 0.30,
            f"{recommended_n} per arm\n{2 * recommended_n} total", color="0.3")
    ax.set(xlabel="Participants per arm", ylabel="Estimated power", ylim=(0, 1),
           xlim=(N_GRID[0] - 5, max(N_GRID[-1], recommended_n) + 40))
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUTPUT_DIR / "task1_power.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / "task1_power.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    streams = np.random.SeedSequence(SEED).spawn(2)
    rng_grid, rng_null = [np.random.default_rng(s) for s in streams]

    # Estimate power and Monte Carlo uncertainty at each sample size.
    rows = []
    for n in N_GRID:
        counts = simulate_trials(int(n), R_GRID, BETA1, rng_grid)
        for model, count in zip(["Adjusted", "Unadjusted"], counts):
            power = count / R_GRID
            mcse = np.sqrt(power * (1 - power) / R_GRID)
            rows.append({"model": model, "n_per_arm": int(n), "power": power,
                         "mcse": mcse,
                         "mc_lower": max(0, power - NORMAL_975 * mcse),
                         "mc_upper": min(1, power + NORMAL_975 * mcse)})
        print(f"n={n}: adjusted={counts[0]/R_GRID:.4f}, "
              f"unadjusted={counts[1]/R_GRID:.4f}", flush=True)
    power_table = pd.DataFrame(rows)

    # Select the first adjusted point where lower end of Monte Carlo interval reaches 80%.
    eligible = power_table[(power_table["model"] == "Adjusted")
                           & (power_table["mc_lower"] >= TARGET_POWER)]
    if eligible.empty:
        raise RuntimeError("No grid point meets the power criterion; extend N_GRID.")
    recommended_n = int(eligible.iloc[0]["n_per_arm"])
    power_table.to_csv(OUTPUT_DIR / "power_grid.csv", index=False)
    make_figure(power_table, recommended_n)

    # Independent null check: beta1=0 means no treatment effect.
    print(f"Running the {R_NULL:,}-trial null check...", flush=True)
    null_counts = simulate_trials(recommended_n, R_NULL, 0.0, rng_null)
    null_rates = null_counts / R_NULL

    # Colleague's claim: average probabilities before calculating odds.
    p_control = np.array([0.35, 0.75])
    p_treatment = expit(logit(p_control) + BETA1)
    p_bar_C, p_bar_T = p_control.mean(), p_treatment.mean()
    marginal_OR = (p_bar_T / (1 - p_bar_T)) / (p_bar_C / (1 - p_bar_C))
    marginal_beta1 = np.log(marginal_OR)

    # Save numerical results used in Task 1 to the text file.
    lines = ["Task 1: Sample size estimation", "", "Model and simulation",
             f"Seed: {SEED}; trials per sample size: {R_GRID:,}.",
             "Equal treatment/control allocation; independent profile B probability 0.5.",
             f"beta0 = {BETA0:.6f}; beta1 = {BETA1:.6f}; beta2 = {BETA2:.6f}",
             f"Control response probabilities (A, B): {p_control[0]:.4f}, {p_control[1]:.4f}",
             f"Treatment response probabilities (A, B): {p_treatment[0]:.4f}, {p_treatment[1]:.4f}",
             f"Two-sided 5% treatment LRT: reject when T > {CRITICAL:.6f}.",
             "", "Power and sample-size recommendation",
             "MCSE is in percentage points; intervals are pointwise 95% MC intervals."]
    for row in power_table.itertuples(index=False):
        lines.append(f"{row.model}, n={row.n_per_arm} per arm: "
                     f"power={100*row.power:.2f}%, MCSE={100*row.mcse:.2f}, "
                     f"95% MC interval=({100*row.mc_lower:.2f}%, {100*row.mc_upper:.2f}%)")
    lines += [f"Recommended sample size: {recommended_n} per arm; {2*recommended_n} total.",
              "Criterion: adjusted lower 95% MC endpoint >= 80%.",
              "", f"Null check: beta1=0, n={recommended_n} per arm, {R_NULL:,} trials.",
              f"Adjusted: {null_counts[0]}/{R_NULL} rejections = {100*null_rates[0]:.2f}%.",
              f"Unadjusted: {null_counts[1]}/{R_NULL} rejections = {100*null_rates[1]:.2f}%.",
              "", "Colleague's claim",
              f"p_bar_C = {p_bar_C:.6f}; p_bar_T = {p_bar_T:.6f}",
              f"Adjusted population coefficient = log(1.6) = {BETA1:.6f}",
              f"Marginal odds ratio = {marginal_OR:.6f}",
              f"Unadjusted population coefficient = log(marginal OR) = {marginal_beta1:.6f}"]
    text = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "results.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
