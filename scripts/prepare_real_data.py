"""Build data/raw/district_monthly.csv and data/raw/yield.csv from the Earth Engine export and the ICRISAT CSV.

    python scripts/prepare_real_data.py --gee district_monthly.csv --icrisat "ICRISAT-District Level Data.csv"

ICRISAT reports yields on 1966 district boundaries; the Earth Engine export uses current (GAUL 2015) districts.
Districts carved out after 1966 are merged back into their parent district (mean of the children, weighted by
`area_km2` if the export has it). Exports made with the current scripts/export_districts.js are already on 1966
boundaries, so the merge leaves them unchanged.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

REQUIRED = ["precip_mm", "tmean_c"]
OPTIONAL = ["pet_mm", "ndvi", "soil_moisture", "tmax_c", "tmin_c", "lat", "heavy_rain_days", "dry_days", "hot_days"]

# {normalised current district: normalised ICRISAT (1966) parent district}
PARENT = {
    "anuppur": "shahdol", "umaria": "shahdol", "ashoknagar": "guna", "burhanpur": "khandwaeastnimar",
    "eastnimar": "khandwaeastnimar", "khandwa": "khandwaeastnimar", "barwani": "khargonewestnimar",
    "westnimar": "khargonewestnimar", "khargone": "khargonewestnimar", "dindori": "mandla", "harda": "hoshangabad",
    "neemuch": "mandsaur", "sheopur": "morena", "katni": "jabalpur", "bhopal": "sehore", "seoni": "seonishivani",
    "singrauli": "sidhi", "alirajpur": "jhabua", "agarmalwa": "shajapur",
}


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def to_parent(gee):
    gee = gee.copy()
    gee["key"] = gee.district.map(lambda s: PARENT.get(norm(s), norm(s)))
    cols = [c for c in REQUIRED + OPTIONAL if c in gee]
    w = gee["area_km2"] if "area_km2" in gee else pd.Series(1.0, index=gee.index)

    def wmean(g):
        ww = w.loc[g.index]
        return pd.Series({c: (g[c] * ww).sum(min_count=1) / ww[g[c].notna()].sum() if g[c].notna().any() else float("nan")
                          for c in cols})
    merged = gee.groupby(["key", "date"])[cols].apply(wmean).reset_index()
    kids = gee.groupby("key").district.unique()
    for k, names in kids.items():
        if len(names) > 1:
            print(f"  {k}: merged {sorted(names)}")
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gee", nargs="+", required=True, help="one or more Earth Engine CSV exports")
    ap.add_argument("--icrisat", required=True)
    ap.add_argument("--out", default="data/raw")
    a = ap.parse_args()

    gee = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in a.gee]).drop_duplicates(["district", "date"])
    gee["date"] = gee["date"].dt.to_period("M").dt.to_timestamp()
    print("Merging post-1966 districts into their parents:")
    gee = to_parent(gee)
    bad = gee[gee[REQUIRED].isna().any(axis=1)].key.unique()  # rolling windows need gap-free rain and temperature
    if len(bad):
        print("Dropping districts with missing rainfall/temperature months:", sorted(bad))
    gee = gee[~gee.key.isin(bad)]

    ic = pd.read_csv(a.icrisat)
    ic.columns = [c.strip() for c in ic.columns]
    ic = ic[ic["State Name"].str.strip().str.lower() == "madhya pradesh"]
    parts = []
    # ICRISAT "Year" is the agricultural year (1966 = 1966-67). Wheat is harvested in the next calendar year.
    for crop, pat, shift in (("soybean", r"SOY[A]?BEAN", 0), ("wheat", r"WHEAT", 1)):
        hits = [c for c in ic.columns if re.search(pat, c.upper()) and "YIELD" in c.upper()]
        if len(hits) != 1:
            sys.exit(f"Expected exactly one {crop} yield column, found {hits}")
        d = ic[["Dist Name", "Year", hits[0]]].rename(columns={"Dist Name": "district_ic", hits[0]: "yield_kg_ha"})
        d = d[d.yield_kg_ha > 0].assign(year=lambda x: x.Year + shift, crop=crop)  # zeros mean "not grown / missing"
        parts.append(d)
    y = pd.concat(parts)
    y["key"] = y["district_ic"].map(norm)

    keys = set(gee.key) & set(y.key)
    print("Earth Engine districts with no ICRISAT match:", sorted(set(gee.key) - keys))
    print("ICRISAT districts with no Earth Engine match:", sorted(set(y.key) - keys))
    print("Fix these in PARENT at the top of this file if they are the same district under different names.")
    if len(keys) < 10:
        sys.exit(f"Only {len(keys)} districts matched; add PARENT entries and rerun.")
    # Display names: ICRISAT name without the alternative after "/" (slashes would break API URLs)
    names = y.drop_duplicates("key").set_index("key")["district_ic"].map(lambda s: s.split("/")[0].strip())
    gee, y = gee[gee.key.isin(keys)].copy(), y[y.key.isin(keys)].copy()
    gee["district"], y["district"] = gee.key.map(names), y.key.map(names)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["district", "date"] + [c for c in REQUIRED + OPTIONAL if c in gee]
    gee[cols].sort_values(["district", "date"]).to_csv(out / "district_monthly.csv", index=False)
    y[["district", "year", "crop", "yield_kg_ha"]].astype({"year": int}).sort_values(["crop", "district", "year"]).to_csv(out / "yield.csv", index=False)
    print(f"Wrote {len(keys)} districts to {out}/ (district_monthly.csv, yield.csv)")


if __name__ == "__main__":
    main()
