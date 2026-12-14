"""Build the derived IEA policy file shipped in data/ from the raw IEA PAMS export.

Usage: python3 ekc_pams_prep.py IEA_PAMS_Export.csv[.gz] data/iea_pams_derived.csv.gz

The IEA terms allow reposting portions of the Policies and Measures Database,
not a full or substantially similar copy. This script therefore keeps only what
the analysis uses: one row per national measure that is not "Announced", with
its start year, end year, the ISO3 codes of its countries, an anonymous id for
its title (used only to count distinct measures), and keyword flags computed
from its title, description and technology fields. No title, description,
link or other text from the database is kept.

The keyword patterns below are the ones previously applied inside
ekc_policy.py, ekc_v1460_cost_policy.py, ekc_v1461_adoption_inference.py and
ekc_v1461_adoption_resource.py; those scripts now read the flags from the
derived file, and their results are unchanged.
"""
import json
import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
p = pd.read_csv(src)
p = p[(p.jurisdiction == "National") & (p.status != "Announced") & p.year.notna()].copy()
txt = (p.title.fillna("") + " " + p.description.fillna("")).str.lower()
tech = p.technologies.fillna("").str.lower()
CLS = {
    "RE": r"renewable|solar|wind|photovoltaic|feed-in|geothermal",
    "CP": r"carbon tax|emissions? trading|cap-and-trade|carbon pric|carbon levy",
    "COAL": r"coal.{0,40}(?:phase|exit|closure|retire|ban)|(?:phase|exit|closure|retire|ban).{0,40}coal",
    "AIR": r"air quality|air pollution|sulphur|sulfur|\bso2\b|\bnox\b|particulate",
}
out = pd.DataFrame(index=p.index)
out["title_id"] = pd.factorize(p.title)[0]
out.loc[p.title.isna(), "title_id"] = -1
out["year"] = p.year.astype(int)
out["yearEnded"] = p.yearEnded
out["countries"] = p.countries.map(
    lambda v: json.dumps([{"iso3": c["iso3"]} for c in json.loads(v)]) if isinstance(v, str) else None)
out["joint_iea_irena"] = p.source.str.startswith("JOIN").astype(int)
for k, rx in CLS.items():
    out[k] = txt.str.contains(rx, regex=True).astype(int)
out["WIND"] = (tech.str.contains("wind") | txt.str.contains(r"\bwind")).astype(int)
out["SOLAR"] = (tech.str.contains("solar") | txt.str.contains(r"solar|photovoltaic")).astype(int)
out.reset_index(drop=True).to_csv(dst, index=False, compression={"method": "gzip", "mtime": 0})
print(f"{len(out)} national measures written to {dst}")
