# Colonial Origins Revisited

A replication and extension of Acemoglu, Johnson & Robinson (2001) — *The Colonial Origins of Comparative Development* — re-examining the identification on AJR's own 64-country sample and on the global panel of 180 countries.

The work uses AJR's published replication data (`avexpr`, `logem4`) together with WCDE v3 lower-secondary completion and World Bank WDI outcomes. Numbers in this repository are reproducible end-to-end from `make all`.

---

## What this repository does

AJR (2001) instrument modern institutional quality with European settler mortality and find a large positive 2SLS coefficient on log GDP per capita. The argument has been extraordinarily influential. The exclusion restriction it relies on — that settler mortality affects modern outcomes only through institutions — is what licenses the causal interpretation.

This repository asks a narrow empirical question: **does AJR's instrument also predict cohort-level education?** If it does, the same instrument reaches modern outcomes through at least two channels (institutions and education), and IV identification cannot decompose them.

The headline finding is that AJR's own institutional measure (`avexpr`, average expropriation risk 1985–95) is itself a strong instrument for lower-secondary completion at independence on AJR's 64-country base sample (first-stage F = 37.13, well above the Stock & Yogo 2005 threshold). On the global panel of 180 countries, the rate of schooling expansion (Δ edu 1950→2000) outperforms `polity2` on every demographic outcome the literature uses. This is consistent with the alternative reading that the channel AJR documents runs partly through education built by Protestant settlers in the places they survived, rather than through institutions alone.

The repository is intended as a constructive empirical companion to AJR's original work — not a refutation of it. Whether institutions matter independently of education is an open empirical question; this repository simply demonstrates that the IV identification in the original paper does not, on AJR's own data, separate the two channels.

---

## Findings at a glance

| Test | Sample | Result |
|---|---|---|
| Religion as IV for education | AJR-64 (n=61) | First-stage F = 10.71, second-stage β̂ = +0.043 on log GDP 2020 |
| Religion as IV for `avexpr` | AJR-64 (n=61) | First-stage F = 9.61, just below Stock & Yogo threshold |
| **`avexpr` as IV for education** | **AJR-64 (n=61)** | **First-stage F = 37.13, β̂ = +0.084, t = 6.74** |
| Empirical floor at LE crossing | Global panel (n=180) | Median 65.0% lower-sec completion at crossing on the ever-colonized subset, matching the cross-country pattern |
| β_g amplification by quartile | Global panel | Q1 baseline β_g = +2.65, Q4 baseline β_g = +0.26; monotonic decline |
| Δ edu vs `polity2` horse race | Global panel (n=96) | Δ edu t = +4.15 on log GDP, +3.64 on LE, −5.91 on TFR, −4.85 on U5MR — beats `polity2` on every outcome |
| Authoritarian + educated countries that crossed | Global panel | 11 cases: Singapore, Cuba, North Korea, Belarus, Bahrain, Kuwait, Azerbaijan, Kazakhstan, Kyrgyzstan, Tajikistan, Turkmenistan |
| Democratic + uneducated countries that did not cross | Global panel | 2 cases: Botswana (borderline), Namibia |

Full details in `findings/` after running the scripts.

---

## Reproduce

Requirements: Python 3.10+ with `pandas`, `numpy`, `statsmodels`, `scipy`, `openpyxl`, `xlrd`.

```bash
pip install -r requirements.txt
make all
```

Three scripts run in sequence:

1. `scripts/iv_2sls_avexpr.py` — religion-as-IV horse race + the structural test (avexpr-as-IV-for-education).
2. `scripts/n61_deep_dive.py` — country-by-country battery on AJR's base sample (correlation matrix, mediation, β_g, crossing-year empirical floor, M-set robustness).
3. `scripts/global_panel.py` — global panel of 180 countries with the rate-of-expansion test, falsifier search, within-region horse race.

Each script writes its findings to `findings/*.json` and supporting tables to `data/*.csv`.

---

## Data

| Dataset | Source | Files |
|---|---|---|
| AJR (2001) replication archive | Acemoglu's data archive at MIT | `data/ajr2001/maketable1.dta`, `maketable1.do`, `readme.TXT` |
| WCDE v3 lower-secondary completion | Wittgenstein Centre for Demography and Global Human Capital | `data/wcde/lower_sec_both.csv`, `lower_sec_female.csv`, `primary_both.csv`, `cohort_completion_both_long.csv` |
| World Bank WDI | World Bank Open Data | `data/wb/gdppercapita_us_inflation_adjusted.csv`, `life_expectancy_years.csv`, `children_per_woman_total_fertility.csv`, `child_mortality_u5.csv` |
| Polity5 | Center for Systemic Peace | `data/p5v2018.xls` |

All data are publicly available; this repository bundles the subsets used so the analysis is fully self-contained.

---

## Citation

If you use this work, please cite:

> Pagadala, R. (2026). *Colonial Origins Revisited: Education as an Alternative Channel in AJR's IV Identification*. Replication repository.

The original paper:

> Acemoglu, D., Johnson, S., & Robinson, J. A. (2001). The Colonial Origins of Comparative Development: An Empirical Investigation. *American Economic Review*, 91(5), 1369–1401.

---

## License

MIT. See `LICENSE`.
