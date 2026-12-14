"""Extract institutional indices from V-Dem (vdemdata R package, data/vdem.RData,
github.com/vdeminstitute/vdemdata). Usage: python3 ekc_vdem_prep.py vdem.RData data/vdem_core.csv.gz
Requires pyreadr."""
import sys
import pyreadr

v = pyreadr.read_r(sys.argv[1])["vdem"]
cols = ["country_name", "country_text_id", "year", "v2x_polyarchy", "v2x_libdem", "v2x_rule", "v2x_corr",
        "v2stfisccap", "v2clrspct", "v2x_civlib", "e_gdppc", "v2x_jucon", "v2xcs_ccsi", "v2stcritrecadm"]
v = v[[c for c in cols if c in v.columns]]
v[v.year >= 1960].to_csv(sys.argv[2], index=False)
