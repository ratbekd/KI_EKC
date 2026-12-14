"""Extract annual bilateral goods exports from the IMF IMTS bulk file (v14.2 prep).

Usage: python ekc_imts_prep.py IMTS_zip out_csv
Keeps annual series for reporter exports (XG_FOB_USD) and reporter imports
(MG_CIF_USD, used as mirror data), years 1960-2022, and writes a long file:
reporter ISO3, partner ISO3, flow (X or M), year, value (million USD).
Reporter and partner codes come from SERIES_CODE (REPORTER.INDICATOR.PARTNER.FREQ).
"""
import sys, zipfile
import pandas as pd

YEARS = [str(y) for y in range(1960, 2023)]


def main(zpath, out):
    z = zipfile.ZipFile(zpath)
    member = z.namelist()[0]
    parts = []
    for ch in pd.read_csv(z.open(member), usecols=["SERIES_CODE", "FREQUENCY"] + YEARS,
                          chunksize=200_000, low_memory=False, encoding="utf-8-sig"):
        ch = ch[ch.FREQUENCY == "Annual"]
        sc = ch.SERIES_CODE.str.split(".", expand=True)
        keep = sc[1].isin(["XG_FOB_USD", "MG_CIF_USD"])
        ch, sc = ch[keep], sc[keep]
        if ch.empty:
            continue
        ch = ch.assign(rep=sc[0], flow=sc[1].str[0], par=sc[2]).drop(columns=["SERIES_CODE", "FREQUENCY"])
        lg = ch.melt(id_vars=["rep", "par", "flow"], var_name="year", value_name="value").dropna()
        parts.append(lg[lg.value > 0])
    df = pd.concat(parts)
    df["year"] = df.year.astype(int)
    df.to_csv(out, index=False, compression="gzip" if out.endswith(".gz") else None)
    print(len(df), df.rep.nunique(), df.par.nunique())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
