"""Extract country-product-year exports from the Harvard Growth Lab Atlas file
(sitc_country_product_year_4.zip, SITC Rev. 2, 4-digit, 1962-2024).
Usage: python3 ekc_sitc_prep.py sitc_country_product_year_4.zip data/sitc4_exports.csv.gz
Output columns: iso, p (4-digit SITC), year, x (exports, current USD)."""
import sys, zipfile
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(src) as z:
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    parts = []
    with z.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=["country_iso3_code", "product_sitc_code", "year", "export_value"],
                              dtype={"product_sitc_code": str}, chunksize=3_000_000):
            ch = ch[ch.export_value > 0]
            parts.append(ch.groupby(["country_iso3_code", "product_sitc_code", "year"], as_index=False).export_value.sum())
X = pd.concat(parts).groupby(["country_iso3_code", "product_sitc_code", "year"], as_index=False).export_value.sum()
X.columns = ["iso", "p", "year", "x"]
X.to_csv(out, index=False)
