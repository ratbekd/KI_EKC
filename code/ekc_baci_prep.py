"""Aggregate a BACI file to exports by country and Pink Sheet commodity (v14.2 prep).

Usage: python ekc_baci_prep.py BACI_zip YEAR out_csv
Reads the BACI_<HS>_Y<YEAR>_*.csv member of the zip in chunks, keeps non-fuel
commodities with a Pink Sheet price, and writes exporter ISO3, commodity, value
(thousand current USD), plus each exporter's total exports.

The HS mapping uses 4- and 6-digit prefixes that are stable across HS92-HS22.
Fuels (HS 27) are left out on purpose: oil and gas prices move energy use and
emissions directly, so they fail the exclusion restriction.
"""
import sys, zipfile
import pandas as pd

HS = {
    "Cocoa": ["1801"], "Coffee": ["0901"], "Tea": ["0902"],
    "Coconut oil": ["151311", "151319"], "Groundnuts": ["1202"], "Fish meal": ["230120"],
    "Groundnut oil": ["1508"], "Palm oil": ["1511"], "Palm kernel oil": ["151321", "151329"],
    "Soybeans": ["1201"], "Soybean oil": ["1507"], "Soybean meal": ["2304"],
    "Barley": ["1003"], "Maize": ["1005"], "Sorghum": ["1007"], "Rice": ["1006"], "Wheat": ["1001"],
    "Banana": ["0803"], "Orange": ["080510"], "Beef": ["0201", "0202"], "Chicken": ["0207"],
    "Lamb": ["0204"], "Shrimp": ["030616", "030617", "030626", "030627", "030636", "030613", "030623"],
    "Sugar": ["1701"], "Tobacco": ["2401"], "Logs": ["4403"], "Sawnwood": ["4407"], "Plywood": ["4412"],
    "Cotton": ["5201"], "Rubber": ["4001"],
    "Phosphate rock": ["2510"], "DAP": ["310530"], "TSP": ["310310"], "Urea": ["310210"],
    "Potassium chloride": ["310420"],
    "Aluminum": ["7601", "2606", "281820"], "Iron ore": ["2601"],
    "Copper": ["2603", "7401", "7402", "7403"], "Lead": ["2607", "7801"], "Tin": ["2609", "8001"],
    "Nickel": ["2604", "7501", "7502"], "Zinc": ["2608", "7901"],
    "Gold": ["710811", "710812", "710813"], "Platinum": ["711011", "711019"], "Silver": ["7106"],
}


def classify(k):
    s = f"{int(k):06d}"
    for name, pre in HS.items():
        if any(s.startswith(p) for p in pre):
            return name
    return None


def main(zpath, year, out):
    z = zipfile.ZipFile(zpath)
    member = [m for m in z.namelist() if f"_Y{year}_" in m][0]
    cc = pd.read_csv(z.open([m for m in z.namelist() if m.startswith("country_codes")][0]))
    iso = cc.set_index("country_code").country_iso3
    tot, com = [], []
    for ch in pd.read_csv(z.open(member), usecols=["i", "k", "v"], chunksize=2_000_000):
        tot.append(ch.groupby("i").v.sum())
        ks = pd.Series(ch.k.unique())
        m = dict(zip(ks, ks.map(classify)))
        ch["com"] = ch.k.map(m)
        ch = ch.dropna(subset=["com"])
        com.append(ch.groupby(["i", "com"]).v.sum())
    tot = pd.concat(tot).groupby(level=0).sum().rename("total")
    com = pd.concat(com).groupby(level=[0, 1]).sum().rename("value").reset_index()
    com = com.merge(tot, left_on="i", right_index=True)
    com["iso_code"] = com.i.map(iso)
    com["year"] = int(year)
    com[["iso_code", "year", "com", "value", "total"]].to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
