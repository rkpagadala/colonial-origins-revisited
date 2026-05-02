"""
iv_2sls_avexpr.py
=================
2SLS instrumental-variable contest using AJR's own institutional
measure (avexpr) on AJR's 64-country base sample.

Two regressions with the same instrument (coloniser religion):
  IV-Education:   protestant -> education(1950) -> log GDP 2020
  IV-Institution: protestant -> avexpr (1985-95) -> log GDP 2020

Plus the structural diagnostic:
  avexpr -> education(1950) -> log GDP 2020

If avexpr functions as a strong instrument for education
(first-stage F > 10), then AJR's own variable cannot be exclusion-
restricted to the institutional channel — the alternative education
channel is empirically active on the same instrument.

Source for avexpr / logem4: Acemoglu, Johnson & Robinson (2001)
replication archive, maketable1.dta, baseco==1 sample.
"""

import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import (AJR, COLONIES, ISO3_TO_WCDE, REGIONS, WCDE, NAME_MAP,
                     load_wb, get_wb, edu_at, load_wcde_panel,
                     write_findings)


# ── Load AJR base sample ──────────────────────────────────────────────

ajr_full = pd.read_stata(os.path.join(AJR, "maketable1.dta"))
ajr = ajr_full[ajr_full["baseco"] == 1][
    ["shortnam", "avexpr", "logem4", "logpgp95"]].copy()
ajr["country"] = ajr["shortnam"].map(ISO3_TO_WCDE)
unmapped = ajr[ajr["country"].isna()]["shortnam"].tolist()
if unmapped:
    raise SystemExit(f"Unmapped ISO3 codes: {unmapped}")
ajr = ajr.set_index("country")


# ── Load WCDE + WB outcomes ──────────────────────────────────────────

lsec_both = load_wcde_panel("lower_sec_both.csv")
gdp = load_wb("gdppercapita_us_inflation_adjusted.csv")
le = load_wb("life_expectancy_years.csv")
tfr = load_wb("children_per_woman_total_fertility.csv")


# ── Build analysis dataset (AJR base sample) ─────────────────────────

rows = []
for country in ajr.index:
    if country not in COLONIES:
        continue  # never-colonized in COLONIES dict — skip
    colonizer, religion = COLONIES[country]
    if colonizer is None:
        continue
    edu50 = edu_at(lsec_both, country, 1950)
    gdp20 = get_wb(gdp, country, 2020)
    le20 = get_wb(le, country, 2020)
    tfr20 = get_wb(tfr, country, 2020)

    rows.append({
        "country": country,
        "colonizer": colonizer,
        "religion": religion,
        "protestant": 1 if religion == "protestant" else 0,
        "edu_1950": edu50,
        "avexpr": float(ajr.loc[country, "avexpr"]),
        "logem4": float(ajr.loc[country, "logem4"]),
        "log_gdp_2020": (np.log(gdp20)
                          if not np.isnan(gdp20) and gdp20 > 0 else np.nan),
        "le_2020": le20,
        "tfr_2020": tfr20,
    })

df = pd.DataFrame(rows)

print("=" * 78)
print("2SLS IV CONTEST: religion -> {education or avexpr} -> log GDP 2020")
print("Source for institutional measure: AJR (2001) avexpr 1985-95")
print("=" * 78)
print(f"\nAJR base-sample colonies in analysis: {len(df)}")
print(f"  Protestant colonizer: {(df.protestant == 1).sum()}")
print(f"  Catholic colonizer:   {(df.protestant == 0).sum()}")


# ── Manual 2SLS implementation ───────────────────────────────────────

def run_2sls(d, endog_col, outcome_col, instrument_col, label):
    sub = d.dropna(subset=[endog_col, outcome_col, instrument_col]).copy()
    n = len(sub)
    Z = sm.add_constant(sub[[instrument_col]].values)
    X = sub[endog_col].values
    Y = sub[outcome_col].values

    fs = sm.OLS(X, Z).fit()
    f_stat = fs.fvalue
    fs_coef = fs.params[1]
    fs_se = fs.bse[1]

    X_hat = fs.fittedvalues
    X2 = sm.add_constant(X_hat)
    ss_naive = sm.OLS(Y, X2).fit()
    ss_coef = ss_naive.params[1]
    resid = Y - (ss_naive.params[0] + ss_coef * X)
    sigma2 = np.sum(resid ** 2) / (n - 2)
    se = float(np.sqrt(sigma2 * np.linalg.inv(X2.T @ X2)[1, 1]))
    ss_t = ss_coef / se

    rf = sm.OLS(Y, Z).fit()
    rf_coef = rf.params[1]
    rf_p = rf.pvalues[1]

    return {
        "label": label, "n": int(n),
        "first_stage_F": round(float(f_stat), 2),
        "first_stage_coef": round(float(fs_coef), 4),
        "first_stage_se": round(float(fs_se), 4),
        "second_stage_coef": round(float(ss_coef), 4),
        "second_stage_se": round(se, 4),
        "second_stage_t": round(float(ss_t), 2),
        "reduced_form_coef": round(float(rf_coef), 4),
        "reduced_form_p": round(float(rf_p), 4),
    }


def print_2sls(r):
    strong = "STRONG" if r["first_stage_F"] > 10 else "weak"
    print(f"\n  {r['label']}  (n={r['n']})")
    print(f"  {'-' * 58}")
    print(f"  First-stage F:        {r['first_stage_F']:>8.2f}  ({strong} instrument)")
    print(f"  First-stage coef:     {r['first_stage_coef']:>+8.3f}  (se={r['first_stage_se']:.3f})")
    print(f"  Second-stage coef:    {r['second_stage_coef']:>+8.4f}  (se={r['second_stage_se']:.4f}, t={r['second_stage_t']:+.2f})")
    print(f"  Reduced form:         {r['reduced_form_coef']:>+8.3f}  (p={r['reduced_form_p']:.4f})")


# ── Religion-as-instrument horse race ────────────────────────────────

print("\n" + "═" * 78)
print("HORSE RACE: protestant religion as instrument for education vs avexpr")
print("═" * 78)

results = {}
for outcome, label in [("log_gdp_2020", "log GDP 2020"),
                        ("le_2020", "Life expectancy 2020"),
                        ("tfr_2020", "TFR 2020")]:
    print(f"\n{'OUTCOME:':<10} {label}")
    edu = run_2sls(df, "edu_1950", outcome, "protestant",
                    f"protestant -> edu_1950 -> {label}")
    inst = run_2sls(df, "avexpr", outcome, "protestant",
                     f"protestant -> avexpr -> {label}")
    print_2sls(edu)
    print_2sls(inst)
    results[outcome] = {"education": edu, "avexpr": inst}


# ── Structural test: avexpr as instrument for education ──────────────

print("\n" + "═" * 78)
print("STRUCTURAL TEST: avexpr as instrument for education")
print("  If avexpr ALSO works as a strong instrument for education,")
print("  AJR's instrument cannot decompose institutional vs education channels.")
print("═" * 78)

structural = run_2sls(df, "edu_1950", "log_gdp_2020", "avexpr",
                       "avexpr -> edu_1950 -> log GDP 2020")
print_2sls(structural)


# ── Summary table ────────────────────────────────────────────────────

print("\n" + "═" * 78)
print("SUMMARY: first-stage F-statistics (Stock & Yogo 2005 threshold = 10)")
print("═" * 78)
print()
print(f"  {'Endogenous':<22} {'GDP F':>8} {'LE F':>8} {'TFR F':>8}")
print(f"  {'-' * 54}")
for endog, label in [("education", "Education 1950"),
                      ("avexpr", "AJR avexpr")]:
    print(f"  {label:<22} "
          f"{results['log_gdp_2020'][endog]['first_stage_F']:>8.2f} "
          f"{results['le_2020'][endog]['first_stage_F']:>8.2f} "
          f"{results['tfr_2020'][endog]['first_stage_F']:>8.2f}")

f_struct = structural["first_stage_F"]
print(f"\n  Structural diagnostic: avexpr as IV for education")
print(f"  First-stage F: {f_struct:.2f}  "
      f"({'STRONG' if f_struct > 10 else 'weak'} instrument)")
print(f"  Second-stage education coefficient on log GDP: "
      f"{structural['second_stage_coef']:+.4f}  (t={structural['second_stage_t']:+.2f})")


# ── Save findings ────────────────────────────────────────────────────

findings = {
    "n": int(len(df)),
    "n_protestant": int((df.protestant == 1).sum()),
    "n_catholic": int((df.protestant == 0).sum()),
    "religion_iv_horse_race": {
        outcome: {arm: results[outcome][arm]
                   for arm in ("education", "avexpr")}
        for outcome in results
    },
    "structural_avexpr_iv_for_education": structural,
}
write_findings("iv_2sls_avexpr.json", findings,
                "scripts/iv_2sls_avexpr.py")
