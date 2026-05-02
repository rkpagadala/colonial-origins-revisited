"""
_utils.py
=========
Shared utilities for the colonial-origins-revisited replication.

Self-contained: no dependency on the parent research repo. Defines
country-name aliasing, the colonial-classification dictionary, WCDE
panel loaders, World Bank WDI loaders, and the development-threshold
constants used in the analysis.
"""

import json
import os
import re
import unicodedata
import datetime as _dt

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(REPO_ROOT, "data")
WCDE = os.path.join(DATA, "wcde")
WB = os.path.join(DATA, "wb")
AJR = os.path.join(DATA, "ajr2001")
FINDINGS = os.path.join(REPO_ROOT, "findings")


# ── Development thresholds (1960 USA benchmarks) ──────────────────────

TFR_THRESHOLD = 3.65   # 1960 USA fertility rate
LE_THRESHOLD = 69.8    # 1960 USA life expectancy (years)


# ── WCDE regional aggregates (excluded from country-level analysis) ──

WCDE_AGGREGATES = {
    "Africa", "Asia", "Europe", "World", "Oceania", "Caribbean",
    "Central America", "South America",
    "Latin America and the Caribbean",
    "Central Asia", "Eastern Africa", "Eastern Asia", "Eastern Europe",
    "Northern Africa", "Northern America", "Northern Europe",
    "Southern Africa", "Southern Asia", "Southern Europe",
    "Western Africa", "Western Asia", "Western Europe",
    "Middle Africa", "South-Eastern Asia",
    "Melanesia", "Micronesia", "Polynesia",
    "Less developed regions", "More developed regions",
    "Least developed countries",
    "Australia and New Zealand", "Channel Islands", "Sub-Saharan Africa",
    "South-Central Asia",
}
REGIONS = WCDE_AGGREGATES

# WB region rows to exclude from WDI CSVs
WB_REGIONS = {
    "africa eastern and southern", "africa western and central", "arab world",
    "caribbean small states", "central europe and the baltics",
    "early-demographic dividend", "east asia & pacific",
    "east asia & pacific (excluding high income)",
    "east asia & pacific (ida & ibrd countries)", "euro area",
    "europe & central asia", "europe & central asia (excluding high income)",
    "europe & central asia (ida & ibrd countries)", "european union",
    "fragile and conflict affected situations",
    "heavily indebted poor countries (hipc)", "high income",
    "ida & ibrd total", "ida blend", "ida only", "ida total", "ibrd only",
    "late-demographic dividend", "latin america & caribbean",
    "latin america & caribbean (excluding high income)",
    "latin america & the caribbean (ida & ibrd countries)",
    "least developed countries: un classification", "low & middle income",
    "low income", "lower middle income", "middle east & north africa",
    "middle east & north africa (excluding high income)",
    "middle east & north africa (ida & ibrd countries)",
    "middle east, north africa, afghanistan & pakistan",
    "middle east, north africa, afghanistan & pakistan (ida & ibrd)",
    "middle east, north africa, afghanistan & pakistan (excluding high income)",
    "middle income", "north america", "not classified", "oecd members",
    "other small states", "pacific island small states",
    "post-demographic dividend", "pre-demographic dividend", "small states",
    "south asia", "south asia (ida & ibrd)", "sub-saharan africa",
    "sub-saharan africa (excluding high income)",
    "sub-saharan africa (ida & ibrd countries)", "upper middle income", "world",
}


# ── Country name aliases ──────────────────────────────────────────────

# WCDE long-form name → World Bank short form (lowercased).
# Two kinds of aliases here: WCDE-style long forms and WB-style comma-
# qualified names (Egypt, Arab Rep. / Bahamas, The / Korea, Rep. / etc.).
NAME_MAP = {
    "Viet Nam": "vietnam",
    "Iran (Islamic Republic of)": "iran, islamic rep.",
    "Republic of Korea": "korea, rep.",
    "United States of America": "united states",
    "United Kingdom of Great Britain and Northern Ireland": "united kingdom",
    "Russian Federation": "russia",
    "United Republic of Tanzania": "tanzania",
    "Democratic Republic of the Congo": "congo, dem. rep.",
    "Congo": "congo, rep.",
    "Bolivia (Plurinational State of)": "bolivia",
    "Venezuela (Bolivarian Republic of)": "venezuela, rb",
    "Republic of Moldova": "moldova",
    "Syrian Arab Republic": "syria",
    "Taiwan Province of China": "taiwan",
    "Lao People's Democratic Republic": "laos",
    "Türkiye": "turkiye",
    "Eswatini": "eswatini",
    "Cabo Verde": "cabo verde",
    "Czechia": "czechia",
    "North Macedonia": "north macedonia",
    "Libyan Arab Jamahiriya": "libya",
    "Hong Kong, China": "hong kong sar, china",
    "Hong Kong Special Administrative Region of China": "hong kong sar, china",
    "Macao Special Administrative Region of China": "macao sar, china",
    "Côte d'Ivoire": "cote d'ivoire",
    "Democratic People's Republic of Korea": "korea, dem. people's rep.",
    "Myanmar": "myanmar",
    "Timor-Leste": "timor-leste",
    "Egypt": "egypt, arab rep.",
    "Gambia": "gambia, the",
    "Bahamas": "bahamas, the",
    "Yemen": "yemen, rep.",
    "Micronesia (Federated States of)": "micronesia, fed. sts.",
    "Brunei Darussalam": "brunei darussalam",
    "Saint Lucia": "st. lucia",
    "Saint Kitts and Nevis": "st. kitts and nevis",
    "Saint Vincent and the Grenadines": "st. vincent and the grenadines",
    "Slovakia": "slovak republic",
    "Kyrgyzstan": "kyrgyz republic",
}

# AJR shortnam (ISO3) → WCDE country name
ISO3_TO_WCDE = {
    "AGO": "Angola", "ARG": "Argentina", "AUS": "Australia",
    "BFA": "Burkina Faso", "BGD": "Bangladesh", "BHS": "Bahamas",
    "BOL": "Bolivia (Plurinational State of)", "BRA": "Brazil",
    "CAN": "Canada", "CHL": "Chile", "CIV": "Côte d'Ivoire",
    "CMR": "Cameroon", "COG": "Congo", "COL": "Colombia",
    "CRI": "Costa Rica", "DOM": "Dominican Republic", "DZA": "Algeria",
    "ECU": "Ecuador", "EGY": "Egypt", "ETH": "Ethiopia",
    "GAB": "Gabon", "GHA": "Ghana", "GIN": "Guinea", "GMB": "Gambia",
    "GTM": "Guatemala", "GUY": "Guyana", "HKG": "Hong Kong, China",
    "HND": "Honduras", "HTI": "Haiti", "IDN": "Indonesia",
    "IND": "India", "JAM": "Jamaica", "KEN": "Kenya", "LKA": "Sri Lanka",
    "MAR": "Morocco", "MDG": "Madagascar", "MEX": "Mexico", "MLI": "Mali",
    "MLT": "Malta", "MYS": "Malaysia", "NER": "Niger", "NGA": "Nigeria",
    "NIC": "Nicaragua", "NZL": "New Zealand", "PAK": "Pakistan",
    "PAN": "Panama", "PER": "Peru", "PRY": "Paraguay", "SDN": "Sudan",
    "SEN": "Senegal", "SGP": "Singapore", "SLE": "Sierra Leone",
    "SLV": "El Salvador", "TGO": "Togo", "TTO": "Trinidad and Tobago",
    "TUN": "Tunisia", "TZA": "United Republic of Tanzania",
    "UGA": "Uganda", "URY": "Uruguay", "USA": "United States of America",
    "VEN": "Venezuela (Bolivarian Republic of)", "VNM": "Viet Nam",
    "ZAF": "South Africa", "ZAR": "Democratic Republic of the Congo",
}

# Polity5 country-name aliases
POLITY_MAP = {
    "Republic of Korea": "Korea South",
    "Democratic People's Republic of Korea": "Korea North",
    "Viet Nam": "Vietnam",
    "Taiwan Province of China": "Taiwan",
    "Iran (Islamic Republic of)": "Iran",
    "Russian Federation": "Russia",
    "United States of America": "United States",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "United Republic of Tanzania": "Tanzania",
    "Democratic Republic of the Congo": "Congo Kinshasa",
    "Congo": "Congo Brazzaville",
    "Bolivia (Plurinational State of)": "Bolivia",
    "Venezuela (Bolivarian Republic of)": "Venezuela",
    "Republic of Moldova": "Moldova",
    "Syrian Arab Republic": "Syria",
    "Lao People's Democratic Republic": "Laos",
    "Eswatini": "Swaziland",
    "Cabo Verde": "Cape Verde",
    "Czechia": "Czech Republic",
    "Myanmar": "Myanmar (Burma)",
    "Côte d'Ivoire": "Ivory Coast",
    "Hong Kong, China": "Hong Kong",
    "Türkiye": "Turkey",
    "Brunei Darussalam": "Brunei",
}


# ── COLONIES dict ─────────────────────────────────────────────────────
# Source: hand-coded from standard colonial-history references. Each
# entry maps WCDE country name to (colonizer, religion). "religion"
# refers to the colonizer's church tradition: Protestant (Britain,
# Netherlands) vs Catholic (Spain, Portugal, France, Belgium, Italy).

COLONIES = {
    # British (Protestant) colonies
    "India": ("Britain", "protestant"),
    "Pakistan": ("Britain", "protestant"),
    "Bangladesh": ("Britain", "protestant"),
    "Sri Lanka": ("Britain", "protestant"),
    "Myanmar": ("Britain", "protestant"),
    "Malaysia": ("Britain", "protestant"),
    "Singapore": ("Britain", "protestant"),
    "Australia": ("Britain", "protestant"),
    "New Zealand": ("Britain", "protestant"),
    "Canada": ("Britain", "protestant"),
    "United States of America": ("Britain", "protestant"),
    "Jamaica": ("Britain", "protestant"),
    "Trinidad and Tobago": ("Britain", "protestant"),
    "Barbados": ("Britain", "protestant"),
    "Guyana": ("Britain", "protestant"),
    "Belize": ("Britain", "protestant"),
    "South Africa": ("Britain", "protestant"),  # Dutch then British
    "Nigeria": ("Britain", "protestant"),
    "Ghana": ("Britain", "protestant"),
    "Kenya": ("Britain", "protestant"),
    "Uganda": ("Britain", "protestant"),
    "United Republic of Tanzania": ("Britain", "protestant"),
    "Zambia": ("Britain", "protestant"),
    "Zimbabwe": ("Britain", "protestant"),
    "Malawi": ("Britain", "protestant"),
    "Botswana": ("Britain", "protestant"),
    "Lesotho": ("Britain", "protestant"),
    "Eswatini": ("Britain", "protestant"),
    "Sierra Leone": ("Britain", "protestant"),
    "Gambia": ("Britain", "protestant"),
    "Egypt": ("Britain", "protestant"),
    "Sudan": ("Britain", "protestant"),
    "Iraq": ("Britain", "protestant"),
    "Jordan": ("Britain", "protestant"),
    "Cyprus": ("Britain", "protestant"),
    "Malta": ("Britain", "protestant"),
    "Fiji": ("Britain", "protestant"),
    "Papua New Guinea": ("Britain", "protestant"),
    "Namibia": ("Britain", "protestant"),
    "Bahamas": ("Britain", "protestant"),
    "Hong Kong, China": ("Britain", "protestant"),
    # Dutch (Protestant)
    "Indonesia": ("Netherlands", "protestant"),
    "Suriname": ("Netherlands", "protestant"),
    # Spanish (Catholic)
    "Mexico": ("Spain", "catholic"),
    "Guatemala": ("Spain", "catholic"),
    "Honduras": ("Spain", "catholic"),
    "El Salvador": ("Spain", "catholic"),
    "Nicaragua": ("Spain", "catholic"),
    "Costa Rica": ("Spain", "catholic"),
    "Panama": ("Spain", "catholic"),
    "Cuba": ("Spain", "catholic"),
    "Dominican Republic": ("Spain", "catholic"),
    "Colombia": ("Spain", "catholic"),
    "Venezuela (Bolivarian Republic of)": ("Spain", "catholic"),
    "Ecuador": ("Spain", "catholic"),
    "Peru": ("Spain", "catholic"),
    "Bolivia (Plurinational State of)": ("Spain", "catholic"),
    "Chile": ("Spain", "catholic"),
    "Argentina": ("Spain", "catholic"),
    "Uruguay": ("Spain", "catholic"),
    "Paraguay": ("Spain", "catholic"),
    "Philippines": ("Spain", "catholic"),  # Spain then USA
    # Portuguese (Catholic)
    "Brazil": ("Portugal", "catholic"),
    "Angola": ("Portugal", "catholic"),
    "Mozambique": ("Portugal", "catholic"),
    "Guinea-Bissau": ("Portugal", "catholic"),
    "Cabo Verde": ("Portugal", "catholic"),
    "Timor-Leste": ("Portugal", "catholic"),
    # French (Catholic)
    "Algeria": ("France", "catholic"),
    "Morocco": ("France", "catholic"),
    "Tunisia": ("France", "catholic"),
    "Senegal": ("France", "catholic"),
    "Mali": ("France", "catholic"),
    "Niger": ("France", "catholic"),
    "Burkina Faso": ("France", "catholic"),
    "Côte d'Ivoire": ("France", "catholic"),
    "Guinea": ("France", "catholic"),
    "Benin": ("France", "catholic"),
    "Togo": ("France", "catholic"),
    "Cameroon": ("France", "catholic"),
    "Chad": ("France", "catholic"),
    "Central African Republic": ("France", "catholic"),
    "Congo": ("France", "catholic"),
    "Gabon": ("France", "catholic"),
    "Madagascar": ("France", "catholic"),
    "Viet Nam": ("France", "catholic"),
    "Cambodia": ("France", "catholic"),
    "Lao People's Democratic Republic": ("France", "catholic"),
    "Syrian Arab Republic": ("France", "catholic"),
    "Lebanon": ("France", "catholic"),
    "Haiti": ("France", "catholic"),
    "Comoros": ("France", "catholic"),
    "Djibouti": ("France", "catholic"),
    # Belgian (Catholic)
    "Democratic Republic of the Congo": ("Belgium", "catholic"),
    "Rwanda": ("Belgium", "catholic"),
    "Burundi": ("Belgium", "catholic"),
    # Italian (Catholic) — limited / brief
    "Libya": ("Italy", "catholic"),
    "Somalia": ("Italy", "catholic"),
    "Eritrea": ("Italy", "catholic"),
    # Never colonized
    "Japan": (None, "none"),
    "China": (None, "none"),
    "Republic of Korea": ("Japan", "none"),  # Japanese colonial
    "Taiwan Province of China": ("Japan", "none"),
    "Thailand": (None, "none"),
    "Iran (Islamic Republic of)": (None, "none"),
    "Ethiopia": (None, "none"),
    "Saudi Arabia": (None, "none"),
    "Türkiye": (None, "none"),
    "Afghanistan": (None, "none"),
    "Nepal": (None, "none"),
    "Bhutan": (None, "none"),
    "Mongolia": (None, "none"),
    "Liberia": (None, "none"),
}


# ── Country aliasing helpers ──────────────────────────────────────────

def _strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s)
                    if not unicodedata.combining(c))


def _normalize_key(name):
    if not isinstance(name, str):
        return ""
    s = _strip_accents(name).lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _add_aliases(df, aliases):
    """For each (alias, canonical) in aliases, ensure df.loc[alias.lower()]
    points at the same row as df.loc[canonical.lower()]."""
    extras = {}
    for alias, canonical in aliases:
        a = alias.lower()
        c = canonical.lower()
        if c in df.index and a not in df.index and a not in extras:
            extras[a] = df.loc[c]
    if extras:
        extra_df = pd.DataFrame(list(extras.values()), index=list(extras.keys()))
        df = pd.concat([df, extra_df])
    return df


def load_wb(filename):
    """Load a World Bank WDI CSV (Country × Year wide format).

    Returns a DataFrame indexed by lowercase country name with year-string
    columns. Adds alias rows so lookups by either WCDE long form or WB
    short form resolve to the same record.
    """
    csv_path = os.path.join(WB, filename)
    df = pd.read_csv(csv_path)
    df["Country"] = df["Country"].str.lower()
    df = df.set_index("Country")
    df = df.apply(pd.to_numeric, errors="coerce")
    # Filter out WB regional aggregates
    df = df[~df.index.isin(WB_REGIONS)]
    # Add aliases so WCDE long-form names resolve too
    aliases = [(wcde, wb) for wcde, wb in NAME_MAP.items()]
    df = _add_aliases(df, aliases)
    return df


def get_wb(df, country, year):
    """Look up a single WB value by country name and year. Tries the WCDE
    long-form name first, then NAME_MAP fallback. Returns NaN if missing."""
    key = NAME_MAP.get(country, country).lower()
    for k in [country.lower(), key]:
        if k in df.index:
            try:
                v = float(df.loc[k, str(year)])
                return v if not np.isnan(v) else np.nan
            except (KeyError, ValueError):
                pass
    return np.nan


# ── WCDE panel loader ────────────────────────────────────────────────

def load_wcde_panel(filename):
    """Load a WCDE wide panel (country × 5-year columns 1950-2025)."""
    df = pd.read_csv(os.path.join(WCDE, filename))
    df = df[~df["country"].isin(REGIONS)].copy()
    return df.set_index("country")


def edu_at(panel, country, year):
    if country not in panel.index:
        return np.nan
    val = panel.loc[country, str(year)]
    try:
        v = float(val)
        return v if not np.isnan(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ── Findings output ──────────────────────────────────────────────────

def write_findings(filename, payload, script_path):
    """Write a JSON findings file. Adds metadata: produced date + script."""
    os.makedirs(FINDINGS, exist_ok=True)
    payload = dict(payload)
    payload["script"] = script_path
    payload["produced"] = _dt.date.today().isoformat()
    out_path = os.path.join(FINDINGS, filename)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    print(f"Findings written: {out_path}")
    return out_path
