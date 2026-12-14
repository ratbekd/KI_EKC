"""Build the estimation panel for the revised EKC paper.

Inputs (Our World in Data, GitHub releases):
  owid-co2-data.csv     CO2, primary energy (substitution method), GDP, population
  owid-energy-data.csv  electricity generation by source, used for clean-energy deployment

The core sample reproduces the original paper: 164 countries, 1965-2022, 7,757 country-years.
"""
import numpy as np
import pandas as pd

def load_panel(co2_path, energy_path):
    d = pd.read_csv(co2_path)
    d = d[d.iso_code.notna() & ~d.iso_code.astype(str).str.startswith("OWID")]
    d = d[(d.year >= 1965) & (d.year <= 2022)]
    d = d.dropna(subset=["co2", "primary_energy_consumption", "gdp", "population"])
    d = d[(d.co2 > 0) & (d.primary_energy_consumption > 0) & (d.gdp > 0)].copy()

    d["y"] = d.gdp / d.population / 1000.0                # thousand 2011 int. $ per person
    d["EI"] = d.primary_energy_consumption / d.gdp        # TWh per $
    d["CI"] = d.co2 / d.primary_energy_consumption        # Mt CO2 per TWh
    d["lnEI"] = np.log(d.EI)
    d["lnCI"] = np.log(d.CI)
    d["lnPy"] = d.lnEI + d.lnCI                           # ln(P/y), emission intensity
    d["lnP"] = np.log(d.co2 / d.population)
    d["lny"] = np.log(d.y)
    d["t"] = d.year - 1990

    e = pd.read_csv(energy_path)

    # Global clean-energy deployment: cumulative world wind + solar generation (TWh),
    # the driver of learning-curve cost declines (Way et al. 2022).
    w = e[e.country == "World"][["year", "wind_electricity", "solar_electricity",
                                  "low_carbon_electricity"]].fillna(0).sort_values("year")
    w = w[w.year >= 1965]
    w["ws"] = w.wind_electricity + w.solar_electricity
    w["Kws_world"] = w.ws.cumsum()
    w["Klc_world"] = w.low_carbon_electricity.cumsum()
    d = d.merge(w[["year", "Kws_world", "Klc_world"]], on="year", how="left")

    # National deployment and pre-sample exposure.
    n = e[["iso_code", "year", "wind_electricity", "solar_electricity",
           "low_carbon_electricity", "electricity_generation",
           "fossil_share_elec"]].copy()
    n = n[n.iso_code.notna()].sort_values(["iso_code", "year"])
    n[["wind_electricity", "solar_electricity", "low_carbon_electricity"]] = \
        n[["wind_electricity", "solar_electricity", "low_carbon_electricity"]].fillna(0)
    n["ws"] = n.wind_electricity + n.solar_electricity
    n["Kws_nat"] = n.groupby("iso_code").ws.cumsum()
    n["Klc_nat"] = n.groupby("iso_code").low_carbon_electricity.cumsum()
    d = d.merge(n[["iso_code", "year", "Kws_nat", "Klc_nat", "electricity_generation",
                   "fossil_share_elec"]], on=["iso_code", "year"], how="left")

    # Exposure to falling clean-electricity costs: share of primary energy delivered
    # as electricity, measured before the cost decline (mean of the first five
    # available years up to 2000). Countries that already used electricity for much
    # of their energy gain more from cheaper clean electricity.
    d["elec_share"] = d.electricity_generation / d.primary_energy_consumption
    pre = d[(d.year <= 2000) & d.elec_share.notna()].sort_values("year")
    expo = pre.groupby("iso_code").head(5).groupby("iso_code").elec_share.mean()
    d["x_elec"] = d.iso_code.map(expo)
    # Fossil electricity as a share of primary energy, same pre-period: the room to
    # switch fuels when clean electricity becomes cheaper.
    pre = pre.assign(fe=pre.elec_share * pre.fossil_share_elec / 100.0).dropna(subset=["fe"])
    expo2 = pre.groupby("iso_code").head(5).groupby("iso_code").fe.mean()
    d["x_fe"] = d.iso_code.map(expo2)
    return d.sort_values(["iso_code", "year"]).reset_index(drop=True)


def mean_growth(d):
    """Average across countries of the trend growth of income per person."""
    g = []
    for _, s in d.groupby("iso_code"):
        if len(s) >= 5:
            g.append(np.polyfit(s.year, s.lny, 1)[0])
    return float(np.mean(g))
