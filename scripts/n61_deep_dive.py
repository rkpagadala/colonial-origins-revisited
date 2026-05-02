"""
n61_deep_dive.py
================
Country-by-country deep dive on the AJR (2001) base sample (~64
former colonies, n=61 after merge with WCDE/WB), examined through
the lens of education-driven demographic convergence.

Outputs:
  data/colonial_country_table_n61.csv  -- one row per country, all indicators
  findings/n61_deep_dive.json          -- statistical findings

Hypothesis battery:
  T1.1 Horse race: outcome ~ z(edu_1950) + z(avexpr) + z(logem4)
  T1.2 Per-country β_g (child edu T+25 vs parent edu T) by quartile
  T1.3 Crossing-year empirical floor: edu-at-cross median + p10
  T1.4 Forward mediation: avexpr -> edu_1950 -> outcome
  T1.5 Correlation matrix on key colonial-era and modern variables
  T3.1 Repeat horse race on AJR's own outcome (loggdppc 1995)
  T3.2 Reverse mediation: edu_1900_cohort -> avexpr -> outcome
  T3.3 avexpr as IV for edu_1950 (structural test)
  M1   Δedu_1925→1950 → Δoutcome_1960→1975
  M2   Female-edu differential
  M7   Settler mortality vs latitude (disease-ecology proxy)
  M10  avexpr temporal mismatch demonstration
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _utils import (AJR, COLONIES, DATA, ISO3_TO_WCDE, NAME_MAP, POLITY_MAP,
                     REGIONS, WCDE, TFR_THRESHOLD, LE_THRESHOLD,
                     load_wb, get_wb, edu_at, load_wcde_panel,
                     write_findings, FINDINGS)


# ── Approximate latitude (degrees, signed) for M7 ────────────────────

COUNTRY_LAT = {
    "Angola": -12.5, "Argentina": -38.4, "Australia": -25.3,
    "Burkina Faso": 12.2, "Bangladesh": 23.7, "Bahamas": 25.0,
    "Bolivia (Plurinational State of)": -16.3, "Brazil": -10.0,
    "Canada": 56.1, "Chile": -35.7, "Côte d'Ivoire": 7.5,
    "Cameroon": 7.4, "Congo": -0.2, "Colombia": 4.6,
    "Costa Rica": 9.9, "Dominican Republic": 18.7, "Algeria": 28.0,
    "Ecuador": -1.8, "Egypt": 26.8, "Gabon": -0.8, "Ghana": 7.9,
    "Guinea": 9.9, "Gambia": 13.4, "Guatemala": 15.8, "Guyana": 4.9,
    "Hong Kong, China": 22.3, "Honduras": 15.2, "Haiti": 18.9,
    "Indonesia": -0.8, "India": 20.6, "Jamaica": 18.1, "Kenya": -0.0,
    "Sri Lanka": 7.9, "Morocco": 31.8, "Madagascar": -18.8,
    "Mexico": 23.6, "Mali": 17.6, "Malta": 35.9, "Malaysia": 4.2,
    "Niger": 17.6, "Nigeria": 9.1, "Nicaragua": 12.9,
    "New Zealand": -40.9, "Pakistan": 30.4, "Panama": 8.5, "Peru": -9.2,
    "Paraguay": -23.4, "Sudan": 12.9, "Senegal": 14.5, "Singapore": 1.4,
    "Sierra Leone": 8.5, "El Salvador": 13.8, "Togo": 8.6,
    "Trinidad and Tobago": 10.7, "Tunisia": 33.9,
    "United Republic of Tanzania": -6.4, "Uganda": 1.4, "Uruguay": -32.5,
    "United States of America": 37.1,
    "Venezuela (Bolivarian Republic of)": 6.4, "Viet Nam": 14.1,
    "South Africa": -30.6, "Democratic Republic of the Congo": -4.0,
}


# ── Approximate independence year for M10 ────────────────────────────

INDEPENDENCE_YEAR = {
    "Argentina": 1816, "Mexico": 1821, "Chile": 1818, "Peru": 1821,
    "Colombia": 1819, "Venezuela (Bolivarian Republic of)": 1821,
    "Ecuador": 1822, "Bolivia (Plurinational State of)": 1825,
    "Uruguay": 1828, "Paraguay": 1811, "Guatemala": 1821,
    "Honduras": 1821, "Nicaragua": 1821, "Costa Rica": 1821,
    "El Salvador": 1821, "Panama": 1903, "Cuba": 1902, "Brazil": 1822,
    "Dominican Republic": 1844, "Haiti": 1804,
    "United States of America": 1776, "Canada": 1867, "Australia": 1901,
    "New Zealand": 1907, "Egypt": 1922, "Iraq": 1932,
    "India": 1947, "Pakistan": 1947, "Bangladesh": 1971,
    "Sri Lanka": 1948, "Myanmar": 1948, "Indonesia": 1945,
    "Philippines": 1946, "Viet Nam": 1945, "Cambodia": 1953,
    "Lao People's Democratic Republic": 1953, "Malaysia": 1957,
    "Singapore": 1965, "Hong Kong, China": 1997, "Bahamas": 1973,
    "Jamaica": 1962, "Trinidad and Tobago": 1962, "Guyana": 1966,
    "Belize": 1981, "Barbados": 1966, "Cyprus": 1960, "Malta": 1964,
    "South Africa": 1910, "Zimbabwe": 1980, "Namibia": 1990,
    "Ghana": 1957, "Nigeria": 1960, "Sierra Leone": 1961,
    "Gambia": 1965, "Kenya": 1963, "Uganda": 1962,
    "United Republic of Tanzania": 1961, "Zambia": 1964, "Malawi": 1964,
    "Botswana": 1966, "Lesotho": 1966, "Eswatini": 1968,
    "Sudan": 1956, "Algeria": 1962, "Tunisia": 1956, "Morocco": 1956,
    "Senegal": 1960, "Mali": 1960, "Niger": 1960, "Burkina Faso": 1960,
    "Côte d'Ivoire": 1960, "Guinea": 1958, "Togo": 1960,
    "Benin": 1960, "Cameroon": 1960, "Madagascar": 1960,
    "Gabon": 1960, "Congo": 1960,
    "Democratic Republic of the Congo": 1960, "Rwanda": 1962,
    "Burundi": 1962, "Angola": 1975, "Mozambique": 1975,
    "Guinea-Bissau": 1974, "Cabo Verde": 1975, "Ethiopia": 1941,
}


# ── Load AJR base sample + WCDE + WB ─────────────────────────────────

ajr_full = pd.read_stata(os.path.join(AJR, "maketable1.dta"))
ajr = ajr_full[ajr_full["baseco"] == 1][
    ["shortnam", "avexpr", "logem4", "logpgp95", "euro1900"]].copy()
ajr["country"] = ajr["shortnam"].map(ISO3_TO_WCDE)
ajr = ajr.set_index("country")

lsec_both = load_wcde_panel("lower_sec_both.csv")
lsec_female = load_wcde_panel("lower_sec_female.csv")
primary_both = load_wcde_panel("primary_both.csv")

cohort = pd.read_csv(os.path.join(WCDE, "cohort_completion_both_long.csv"))
cohort = cohort[~cohort["country"].isin(REGIONS)]


def cohort_lsec(country, cohort_year):
    sub = cohort[(cohort["country"] == country)
                  & (cohort["cohort_year"] == cohort_year)]
    if len(sub) == 0:
        return np.nan
    return float(sub.iloc[0]["lower_sec"])


gdp = load_wb("gdppercapita_us_inflation_adjusted.csv")
le = load_wb("life_expectancy_years.csv")
tfr = load_wb("children_per_woman_total_fertility.csv")
u5mr = load_wb("child_mortality_u5.csv")


polity_df = pd.read_excel(os.path.join(DATA, "p5v2018.xls"))
polity_2015 = polity_df[polity_df.year == 2015][
    ["country", "polity2"]].set_index("country")


def get_polity_2015(country):
    pname = POLITY_MAP.get(country, country)
    if pname in polity_2015.index:
        v = polity_2015.loc[pname, "polity2"]
        return float(v) if not np.isnan(v) else np.nan
    return np.nan


def first_crossing_year(country):
    for yr in range(1960, 2023):
        t = get_wb(tfr, country, yr); l = get_wb(le, country, yr)
        if not np.isnan(t) and not np.isnan(l):
            if t < TFR_THRESHOLD and l > LE_THRESHOLD:
                return yr
    return np.nan


def edu_at_year_interp(country, year):
    if pd.isna(year):
        return np.nan
    yr_lo = int(year // 5) * 5
    yr_hi = yr_lo + 5
    v_lo = edu_at(lsec_both, country, yr_lo)
    v_hi = edu_at(lsec_both, country, yr_hi)
    if np.isnan(v_lo) and np.isnan(v_hi):
        return np.nan
    if np.isnan(v_lo):
        return v_hi
    if np.isnan(v_hi):
        return v_lo
    w = (year - yr_lo) / 5.0
    return v_lo * (1 - w) + v_hi * w


# ── Build country table ──────────────────────────────────────────────

print("=" * 78)
print("AJR n=61 DEEP DIVE: building country table")
print("=" * 78)

rows = []
drop_log = []
for country in ajr.index:
    in_colonies = country in COLONIES
    colonizer, religion = COLONIES.get(country, (None, "none"))
    if colonizer is None:
        drop_log.append((country, "never colonized"))
        continue
    edu_1950 = edu_at(lsec_both, country, 1950)
    if np.isnan(edu_1950):
        drop_log.append((country, "no edu_1950"))
        continue
    rows.append({
        "country": country,
        "shortnam": ajr.loc[country, "shortnam"],
        "colonizer": colonizer,
        "religion": religion,
        "protestant": 1 if religion == "protestant" else 0,
        "independence_year": INDEPENDENCE_YEAR.get(country, np.nan),
        "latitude": COUNTRY_LAT.get(country, np.nan),
        "avexpr": float(ajr.loc[country, "avexpr"]),
        "logem4": float(ajr.loc[country, "logem4"]),
        "logpgp95_ajr": float(ajr.loc[country, "logpgp95"]),
        "euro1900": float(ajr.loc[country, "euro1900"]),
        "polity2_2015": get_polity_2015(country),
        "edu_1900_cohort_lsec": cohort_lsec(country, 1900),
        "edu_1925_cohort_lsec": cohort_lsec(country, 1925),
        "edu_1950": edu_1950,
        "edu_1975": edu_at(lsec_both, country, 1975),
        "edu_2000": edu_at(lsec_both, country, 2000),
        "edu_2020": edu_at(lsec_both, country, 2020),
        "edu_female_1950": edu_at(lsec_female, country, 1950),
        "primary_1950": edu_at(primary_both, country, 1950),
        "log_gdp_1960": (np.log(get_wb(gdp, country, 1960))
                          if get_wb(gdp, country, 1960) > 0 else np.nan),
        "log_gdp_2020": (np.log(get_wb(gdp, country, 2020))
                          if get_wb(gdp, country, 2020) > 0 else np.nan),
        "le_1960": get_wb(le, country, 1960),
        "le_1975": get_wb(le, country, 1975),
        "le_2020": get_wb(le, country, 2020),
        "tfr_1960": get_wb(tfr, country, 1960),
        "tfr_1975": get_wb(tfr, country, 1975),
        "tfr_2020": get_wb(tfr, country, 2020),
        "u5mr_1960": get_wb(u5mr, country, 1960),
        "u5mr_2015": get_wb(u5mr, country, 2015),
        "crossing_year": first_crossing_year(country),
    })

df = pd.DataFrame(rows).sort_values("country").reset_index(drop=True)
df["edu_at_cross"] = df.apply(
    lambda r: edu_at_year_interp(r["country"], r["crossing_year"]), axis=1)

print(f"\nAJR base: {len(ajr)}, after merge: {len(df)}")
print(f"Drops: {len(drop_log)}")
for c, why in drop_log:
    print(f"  - {c}: {why}")
print(f"  Protestant: {(df.protestant == 1).sum()}")
print(f"  Catholic:   {(df.protestant == 0).sum()}")

csv_path = os.path.join(DATA, "colonial_country_table_n61.csv")
df.to_csv(csv_path, index=False)
print(f"\nCountry table: {csv_path}")


# ── Helpers ─────────────────────────────────────────────────────────

def zscore(s):
    s = pd.Series(s)
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * np.nan


def vif(X_df):
    out = {}
    for c in X_df.columns:
        if c == "const":
            continue
        y = X_df[c].values
        Xo = X_df.drop(columns=[c]).values
        try:
            r2 = sm.OLS(y, Xo).fit().rsquared
            out[c] = 1.0 / (1.0 - r2) if r2 < 0.9999 else float("inf")
        except Exception:
            out[c] = float("nan")
    return out


# ── T1.5 Correlation matrix ──────────────────────────────────────────

print("\n" + "═" * 78)
print("T1.5 CORRELATION MATRIX")
print("═" * 78)
corr_cols = ["edu_1900_cohort_lsec", "edu_1925_cohort_lsec", "edu_1950",
             "logem4", "avexpr", "polity2_2015", "protestant",
             "log_gdp_2020", "le_2020", "tfr_2020"]
corr_mat = df[corr_cols].corr()
print(corr_mat.round(2).to_string())
key_corrs = {
    "corr_edu1900_avexpr": float(corr_mat.loc["edu_1900_cohort_lsec", "avexpr"]),
    "corr_edu1900_logem4": float(corr_mat.loc["edu_1900_cohort_lsec", "logem4"]),
    "corr_edu1950_avexpr": float(corr_mat.loc["edu_1950", "avexpr"]),
    "corr_edu1950_loggdp2020": float(corr_mat.loc["edu_1950", "log_gdp_2020"]),
    "corr_avexpr_loggdp2020": float(corr_mat.loc["avexpr", "log_gdp_2020"]),
    "corr_protestant_edu1950": float(corr_mat.loc["protestant", "edu_1950"]),
}


# ── T1.1 + T3.1 Horse race ──────────────────────────────────────────

print("\n" + "═" * 78)
print("T1.1 HORSE RACE: outcome ~ z(edu_1950) + z(avexpr) + z(logem4)")
print("  + T3.1: same model with AJR's loggdppc_1995")
print("═" * 78)

horse_race = {}
for outcome in ["log_gdp_2020", "le_2020", "tfr_2020", "logpgp95_ajr"]:
    sub = df.dropna(subset=[outcome, "edu_1950", "avexpr", "logem4"]).copy()
    n = len(sub)
    X = pd.DataFrame({
        "const": np.ones(n),
        "z_edu_1950": zscore(sub["edu_1950"]).values,
        "z_avexpr": zscore(sub["avexpr"]).values,
        "z_logem4": zscore(sub["logem4"]).values,
    }, index=sub.index)
    fit = sm.OLS(sub[outcome].values, X.values).fit()
    vifs = vif(X)
    print(f"\n  {outcome}  (n={n}, R²={fit.rsquared:.3f})")
    for i, name in enumerate(X.columns):
        if name == "const":
            continue
        print(f"    {name:<14} coef={fit.params[i]:+.4f} t={fit.tvalues[i]:+.2f} p={fit.pvalues[i]:.4f} VIF={vifs[name]:.1f}")
    horse_race[outcome] = {
        "n": int(n),
        "edu_coef": round(float(fit.params[1]), 4),
        "edu_t": round(float(fit.tvalues[1]), 2),
        "edu_p": round(float(fit.pvalues[1]), 4),
        "avexpr_coef": round(float(fit.params[2]), 4),
        "avexpr_t": round(float(fit.tvalues[2]), 2),
        "avexpr_p": round(float(fit.pvalues[2]), 4),
        "logem4_coef": round(float(fit.params[3]), 4),
        "logem4_t": round(float(fit.tvalues[3]), 2),
        "logem4_p": round(float(fit.pvalues[3]), 4),
        "r2": round(float(fit.rsquared), 3),
    }


# ── Univariate R² (for variance comparison) ───────────────────────

print("\n" + "═" * 78)
print("UNIVARIATE R² ON AJR-64 (for variance comparison)")
print("═" * 78)

univar_r2 = {}
for p in ["edu_1950", "avexpr", "logem4", "edu_1900_cohort_lsec", "protestant"]:
    sub = df.dropna(subset=[p, "log_gdp_2020"])
    X = sm.add_constant(sub[p].values)
    fit = sm.OLS(sub["log_gdp_2020"].values, X).fit()
    univar_r2[p] = {"r2": round(float(fit.rsquared), 3), "n": int(len(sub))}
    print(f"  {p:<28} R²={fit.rsquared:.3f}  (n={len(sub)})")
sub_er = df.dropna(subset=["edu_1950", "protestant", "log_gdp_2020"])
fit_er = sm.OLS(sub_er["log_gdp_2020"].values,
                 sm.add_constant(sub_er[["edu_1950", "protestant"]].values)).fit()
univar_r2["edu_plus_religion"] = {
    "r2": round(float(fit_er.rsquared), 3), "n": int(len(sub_er))}
print(f"  edu+religion                R²={fit_er.rsquared:.3f}")


# ── T1.4 + T3.2 Mediation ───────────────────────────────────────────

print("\n" + "═" * 78)
print("T1.4 MEDIATION: avexpr -> edu_1950 -> outcome (and reverse)")
print("═" * 78)


def baron_kenny(d, treat, mediator, outcome, n_boot=2000, seed=42):
    sub = d.dropna(subset=[treat, mediator, outcome]).copy()
    n = len(sub)
    Y = sub[outcome].values
    M = sub[mediator].values
    T = sub[treat].values
    a_fit = sm.OLS(M, sm.add_constant(T)).fit()
    a, sa = a_fit.params[1], a_fit.bse[1]
    b_fit = sm.OLS(Y, sm.add_constant(np.column_stack([M, T]))).fit()
    b, sb = b_fit.params[1], b_fit.bse[1]
    cprime = b_fit.params[2]
    c_fit = sm.OLS(Y, sm.add_constant(T)).fit()
    c = c_fit.params[1]
    indirect = a * b
    sobel_se = np.sqrt(b ** 2 * sa ** 2 + a ** 2 * sb ** 2)
    sobel_z = indirect / sobel_se if sobel_se > 0 else np.nan
    sobel_p = (2 * (1 - stats.norm.cdf(abs(sobel_z)))
                if not np.isnan(sobel_z) else np.nan)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        s = rng.choice(np.arange(n), size=n, replace=True)
        try:
            af = sm.OLS(M[s], sm.add_constant(T[s])).fit().params[1]
            bf = sm.OLS(Y[s], sm.add_constant(np.column_stack([M[s], T[s]]))).fit().params[1]
            boot.append(af * bf)
        except Exception:
            pass
    ci_lo, ci_hi = (np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan))
    return {
        "n": int(n),
        "total_c": round(float(c), 4),
        "direct_cprime": round(float(cprime), 4),
        "indirect_ab": round(float(indirect), 4),
        "indirect_ci_lo": round(float(ci_lo), 4),
        "indirect_ci_hi": round(float(ci_hi), 4),
        "sobel_z": round(float(sobel_z), 2),
        "sobel_p": round(float(sobel_p), 4),
        "prop_mediated": (round(float(indirect / c), 3) if c != 0 else np.nan),
    }


mediation = {}
for outcome in ["log_gdp_2020", "le_2020", "tfr_2020"]:
    fwd = baron_kenny(df, "avexpr", "edu_1950", outcome)
    rev = baron_kenny(df, "edu_1900_cohort_lsec", "avexpr", outcome)
    print(f"\n  {outcome}:")
    print(f"    Forward (avexpr -> edu_1950 -> outcome): "
          f"prop_mediated={fwd['prop_mediated']}, Sobel z={fwd['sobel_z']}")
    print(f"    Reverse (edu_1900 -> avexpr -> outcome): "
          f"prop_mediated={rev['prop_mediated']}, Sobel z={rev['sobel_z']}")
    mediation[outcome] = {"forward": fwd, "reverse": rev}


# ── T1.3 + M1 Crossing-year + first-difference ───────────────────────

print("\n" + "═" * 78)
print("T1.3 EMPIRICAL FLOOR AT CROSSING + M1 FIRST-DIFFERENCE")
print("═" * 78)

GLOBAL_LSEC_AT_LE_CROSS_MEDIAN = 65.0  # paper's global panel statistic
GLOBAL_LSEC_AT_LE_CROSS_P10 = 42.0

crossers = df.dropna(subset=["edu_at_cross", "crossing_year"]).copy()
print(f"\n  Crossers with edu-at-cross measurable: n = {len(crossers)}")
eac = crossers["edu_at_cross"]
print(f"  Lower-sec at crossing: median={eac.median():.1f}% (global: {GLOBAL_LSEC_AT_LE_CROSS_MEDIAN}%), "
      f"p10={eac.quantile(0.1):.1f}% (global: {GLOBAL_LSEC_AT_LE_CROSS_P10}%)")
crossing_summary = {
    "n_crossers_with_edu": int(len(crossers)),
    "edu_at_cross_median_pct": round(float(eac.median()), 1),
    "edu_at_cross_p10_pct": round(float(eac.quantile(0.1)), 1),
}

print(f"\n  M1 first-difference: Δedu_1925→1950 → Δoutcome_1960→1975")
fd = {}
for outcome_col, base_col in [("le_1975", "le_1960"), ("tfr_1975", "tfr_1960")]:
    sub = df.dropna(subset=["edu_1925_cohort_lsec", "edu_1950",
                              outcome_col, base_col]).copy()
    sub["d_edu"] = sub["edu_1950"] - sub["edu_1925_cohort_lsec"]
    sub["d_out"] = sub[outcome_col] - sub[base_col]
    X = sm.add_constant(sub["d_edu"].values)
    fit = sm.OLS(sub["d_out"].values, X).fit()
    print(f"    Δ{outcome_col[:-5]}: β={fit.params[1]:+.4f}, t={fit.tvalues[1]:+.2f}, "
          f"p={fit.pvalues[1]:.4f}")
    fd[outcome_col] = {
        "n": int(len(sub)), "beta": round(float(fit.params[1]), 4),
        "t": round(float(fit.tvalues[1]), 2),
        "p": round(float(fit.pvalues[1]), 4),
    }


# ── T1.2 β_g by quartile ────────────────────────────────────────────

print("\n" + "═" * 78)
print("T1.2 β_g BY edu_1950 QUARTILE")
print("═" * 78)

bg_data = df.dropna(subset=["edu_1950", "edu_1975"]).copy()
bg_data["bucket"] = pd.qcut(bg_data["edu_1950"], q=4,
                              labels=["Q1_low", "Q2", "Q3", "Q4_high"],
                              duplicates="drop")
bg = {}
print(f"\n  {'Bucket':<10} {'n':>3} {'edu_1950 mean':>14} {'β_g':>10} {'t':>6}")
for bucket in bg_data["bucket"].cat.categories:
    sub = bg_data[bg_data["bucket"] == bucket]
    if len(sub) < 4:
        continue
    fit = sm.OLS(sub["edu_1975"].values,
                  sm.add_constant(sub["edu_1950"].values)).fit()
    print(f"  {bucket:<10} {len(sub):>3} {sub['edu_1950'].mean():>14.1f} "
          f"{fit.params[1]:>+10.3f} {fit.tvalues[1]:>+6.2f}")
    bg[str(bucket)] = {
        "n": int(len(sub)),
        "edu_1950_mean": round(float(sub["edu_1950"].mean()), 1),
        "beta_g": round(float(fit.params[1]), 3),
        "t": round(float(fit.tvalues[1]), 2),
    }


# ── M-set ───────────────────────────────────────────────────────────

print("\n" + "═" * 78)
print("M-SET ROBUSTNESS")
print("═" * 78)

# M2 female differential
m2 = {}
print("\n  M2: Female vs both-sexes edu_1950 as predictor of LE_2020")
for predictor in ["edu_1950", "edu_female_1950"]:
    sub = df.dropna(subset=[predictor, "le_2020"])
    fit = sm.OLS(sub["le_2020"].values,
                  sm.add_constant(sub[predictor].values)).fit()
    print(f"    {predictor:<20} β={fit.params[1]:+.4f}, t={fit.tvalues[1]:+.2f}, "
          f"R²={fit.rsquared:.3f}")
    m2[predictor] = {"beta": round(float(fit.params[1]), 4),
                     "t": round(float(fit.tvalues[1]), 2),
                     "r2": round(float(fit.rsquared), 3),
                     "n": int(len(sub))}

# M7 logem4 vs latitude
print("\n  M7: Settler mortality vs |latitude| (disease-ecology proxy)")
sub = df.dropna(subset=["logem4", "latitude"]).copy()
sub["abs_lat"] = sub["latitude"].abs()
fit = sm.OLS(sub["logem4"].values,
              sm.add_constant(sub["abs_lat"].values)).fit()
m7_corr = float(sub[["logem4", "abs_lat"]].corr().iloc[0, 1])
print(f"    n={len(sub)}, corr={m7_corr:+.3f}, R²={fit.rsquared:.3f}")
m7 = {"n": int(len(sub)), "corr_logem4_abs_lat": round(m7_corr, 3),
      "r2_logem4_on_abs_lat": round(float(fit.rsquared), 3)}

# M10 avexpr temporal mismatch
print("\n  M10: avexpr (1985-95) is post-independence for nearly the whole sample")
sub = df.dropna(subset=["independence_year"]).copy()
sub["years_post_indep"] = 1990 - sub["independence_year"]
print(f"    median years post-independence: {sub['years_post_indep'].median():.0f}")
print(f"    n with avexpr > 25 years post-independence: "
      f"{(sub['years_post_indep'] > 25).sum()} of {len(sub)}")
m10 = {
    "n_with_independence": int(len(sub)),
    "median_years_post_indep": int(sub["years_post_indep"].median()),
    "n_avexpr_25plus_years_post_indep": int((sub["years_post_indep"] > 25).sum()),
}


# ── T3.3 avexpr as IV for education ──────────────────────────────────

print("\n" + "═" * 78)
print("T3.3 STRUCTURAL: avexpr as instrument for education")
print("═" * 78)

sub = df.dropna(subset=["avexpr", "edu_1950", "log_gdp_2020"]).copy()
n_iv = len(sub)
fs = sm.OLS(sub["edu_1950"].values,
             sm.add_constant(sub[["avexpr"]].values)).fit()
edu_hat = fs.fittedvalues
ss = sm.OLS(sub["log_gdp_2020"].values,
             sm.add_constant(edu_hat)).fit()
ss_coef = ss.params[1]
resid = sub["log_gdp_2020"].values - (ss.params[0] + ss_coef * sub["edu_1950"].values)
sigma2 = np.sum(resid ** 2) / (n_iv - 2)
X2 = sm.add_constant(edu_hat)
ss_se = float(np.sqrt(sigma2 * np.linalg.inv(X2.T @ X2)[1, 1]))
ss_t = ss_coef / ss_se
t33 = {
    "n": int(n_iv),
    "first_stage_F": round(float(fs.fvalue), 2),
    "second_stage_edu_coef": round(float(ss_coef), 4),
    "second_stage_t": round(float(ss_t), 2),
}
print(f"  n = {n_iv}")
print(f"  First-stage F (avexpr -> edu_1950): {t33['first_stage_F']:.2f} "
      f"({'STRONG' if t33['first_stage_F'] > 10 else 'weak'})")
print(f"  Second-stage edu coef on log GDP: {t33['second_stage_edu_coef']:+.4f} "
      f"(t={t33['second_stage_t']:+.2f})")


# ── Save findings ────────────────────────────────────────────────────

findings = {
    "n_ajr_base": int(len(ajr)),
    "n_n61_sample": int(len(df)),
    "n_protestant": int((df.protestant == 1).sum()),
    "n_catholic": int((df.protestant == 0).sum()),
    "n_crossed_by_2022": int(df["crossing_year"].notna().sum()),
    "drops": [{"country": c, "reason": w} for c, w in drop_log],
    "correlations": {k: round(v, 3) for k, v in key_corrs.items()},
    "horse_race": horse_race,
    "univar_r2_log_gdp_2020": univar_r2,
    "mediation": mediation,
    "crossing_year_floor": crossing_summary,
    "first_difference_M1": fd,
    "beta_g_buckets": bg,
    "m2_female_differential": m2,
    "m7_settler_mortality_vs_latitude": m7,
    "m10_avexpr_temporal_mismatch": m10,
    "t33_avexpr_iv_for_education": t33,
}
write_findings("n61_deep_dive.json", findings, "scripts/n61_deep_dive.py")
