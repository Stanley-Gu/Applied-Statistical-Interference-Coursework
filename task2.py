"""Task 2: the COMPETE trial.

Place adsl.xls and adacrm.xls in the data folder beside this script.
Methods: binomial GLM examples tutorial.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logit
import statsmodels.api as sm
import statsmodels.formula.api as smf


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "task2_output"


def main():
    # Data and clinical question: link participant IDs and check treatment allocation.
    adsl = pd.read_excel(next(DATA_DIR.rglob("adsl.xls")), engine="xlrd")
    adacrm = pd.read_excel(next(DATA_DIR.rglob("adacrm.xls")), engine="xlrd")
    data = adsl[["subjid", "group"]].merge(
        adacrm[["subjid", "group", "fasfl", "rrydl"]], on="subjid",
        how="outer", suffixes=("", "_adacrm"), validate="one_to_one", indicator=True)
    if not (data["_merge"].eq("both").all()
            and data["group"].eq(data["group_adacrm"]).all()):
        raise ValueError("Participant IDs or treatment allocations disagree.")

    # Keep aspirin (group 1) and metoprolol (group 4).
    data = data[data["group"].isin([1, 4])].copy()
    counts = {}
    for group, arm in [(1, "Aspirin"), (4, "Metoprolol")]:
        arm_data = data[data["group"] == group]
        fas = arm_data[arm_data["fasfl"] == 1]
        observed = fas.dropna(subset=["rrydl"])
        counts[arm] = {"randomised": len(arm_data), "fas": len(fas),
                       "n": len(observed), "responders": int(observed["rrydl"].eq(1).sum())}
    A, M = counts["Aspirin"], counts["Metoprolol"]
    n_A, n_M = A["n"], M["n"]
    r_A, r_M = A["responders"], M["responders"]
    p_A, p_M = r_A / n_A, r_M / n_M

    # Table 1: counts and response rates use observed FAS denominators.
    table1 = pd.DataFrame({
        arm: [c["randomised"], c["fas"], c["fas"]-c["n"], c["n"],
              c["responders"], round(100*c["responders"]/c["n"], 2)]
        for arm, c in counts.items()
    }, index=["Randomised", "Full analysis set (FAS)",
              "FAS with missing primary outcome", "FAS with observed primary outcome",
              "Participants responded", "Response rate in observed FAS participants (%)"])

    # Model and estimation: Y_i ~ Bin(1,p_i), logit(p_i)=beta0+beta1*x_i.
    dat = data[data["fasfl"] == 1].dropna(subset=["rrydl"]).copy()
    dat["y"] = dat["rrydl"].map({1: 1, 2: 0})
    dat["x"] = dat["group"].eq(1).astype(int)
    fit = smf.glm("y ~ x", data=dat, family=sm.families.Binomial()).fit()
    if not fit.converged:
        raise RuntimeError("Binomial GLM did not converge.")
    beta0_hat, beta1_hat = fit.params["Intercept"], fit.params["x"]

    # Direct MLE calculations shown in the report.
    beta0_direct = logit(p_M)
    beta1_direct = logit(p_A) - logit(p_M)
    se_direct = np.sqrt(1/r_A + 1/(n_A-r_A) + 1/r_M + 1/(n_M-r_M))

    # The GLM covariance matrix is the inverse estimated Fisher information.
    se_beta1 = np.sqrt(fit.cov_params().loc["x", "x"])
    z_975 = norm.ppf(0.975)
    OR_hat = np.exp(beta1_hat)
    OR_lower, OR_upper = np.exp([beta1_hat-z_975*se_beta1, beta1_hat+z_975*se_beta1])

    # Difference in response probabilities: aspirin minus metoprolol.
    Delta_hat = p_A - p_M
    se_Delta = np.sqrt(p_A*(1-p_A)/n_A + p_M*(1-p_M)/n_M)
    Delta_lower, Delta_upper = Delta_hat + np.array([-1, 1])*z_975*se_Delta
    table2 = pd.DataFrame({"Measure": ["Odds ratio", "Additional responders per 100"],
                           "Estimate": [OR_hat, 100*Delta_hat],
                           "95% CI lower": [OR_lower, 100*Delta_lower],
                           "95% CI upper": [OR_upper, 100*Delta_upper]})

    # Save the report tables and calculations.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table1.to_csv(OUTPUT_DIR / "participant_accounting.csv", index_label="Data type")
    table2.to_csv(OUTPUT_DIR / "effect_estimates.csv", index=False)
    lines = ["Task 2: The COMPETE trial", "Aspirin versus metoprolol",
             f"Total randomised across all four arms: {len(adsl):,}.", "",
             "Table 1: Participant summary for the analysis",
             table1.to_string(float_format=lambda v: f"{v:g}"),
             "", "Participants outside FAS",
             f"Aspirin: {A['randomised']-A['fas']}; Metoprolol: {M['randomised']-M['fas']}",
             "", "Model and estimation",
             "Binomial logistic regression: y ~ x, where x=1 for aspirin and 0 for metoprolol.",
             f"p_A = {r_A}/{n_A} = {p_A:.6f}; p_M = {r_M}/{n_M} = {p_M:.6f}",
             f"GLM estimates: beta0_hat = {beta0_hat:.6f}; beta1_hat = {beta1_hat:.6f}",
             f"Direct beta0_hat = log({r_M}/{n_M-r_M}) = {beta0_direct:.6f}",
             f"Direct beta1_hat = log(({r_A}/{n_A-r_A})/({r_M}/{n_M-r_M})) = {beta1_direct:.6f}",
             f"SE(beta1_hat), inverse Fisher information: {se_beta1:.5f}",
             f"SE(beta1_hat) = sqrt(1/{r_A}+1/{n_A-r_A}+1/{r_M}+1/{n_M-r_M}) = {se_direct:.5f}",
             f"OR_hat = exp(beta1_hat) = {OR_hat:.4f}",
             f"95% OR interval = exp(beta1_hat +/- 1.96*SE) = ({OR_lower:.4f}, {OR_upper:.4f})",
             "", "Difference in treatment effects",
             f"Delta_hat = p_A - p_M = {Delta_hat:.5f}",
             f"SE(Delta_hat) = sqrt(p_A*(1-p_A)/{n_A}+p_M*(1-p_M)/{n_M}) = {se_Delta:.5f}",
             f"95% interval = Delta_hat +/- 1.96*SE = ({Delta_lower:.5f}, {Delta_upper:.5f})",
             "", "Table 2: Treatment effects for aspirin relative to metoprolol",
             f"Odds ratio: {OR_hat:.4f}; 95% CI ({OR_lower:.4f}, {OR_upper:.4f})",
             f"Additional responders per 100: {100*Delta_hat:.2f}; "
             f"95% CI ({100*Delta_lower:.2f}, {100*Delta_upper:.2f})"]
    text = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "results.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"Outputs saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
