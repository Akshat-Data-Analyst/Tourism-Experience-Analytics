"""
data_prep.py
Loads the 10 Excel files, cleans them and joins them into ONE analysis-ready table
(one row per transaction / review).
"""
from pathlib import Path
import numpy as np
import pandas as pd

def _find_data_dir() -> Path:
    """Find the data folder whatever its capitalisation (data / Data / DATA)."""
    base = Path(__file__).parent
    for p in base.iterdir():
        if p.is_dir() and p.name.lower() == "data":
            return p
    return base / "data"


DATA_DIR = _find_data_dir()


def find_file(name: str) -> Path:
    """Case-insensitive file lookup inside the data folder."""
    for p in DATA_DIR.glob("*"):
        if p.name.lower() == name.lower():
            return p
    return DATA_DIR / name
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _read(name: str) -> pd.DataFrame:
    return pd.read_excel(find_file(name))


def load_raw() -> dict:
    """Read every source file into a dict of DataFrames."""
    return {
        "transaction": _read("Transaction.xlsx"),
        "user": _read("User.xlsx"),
        "city": _read("City.xlsx"),
        "country": _read("Country.xlsx"),
        "region": _read("Region.xlsx"),
        "continent": _read("Continent.xlsx"),
        "mode": _read("Mode.xlsx"),
        "type": _read("Type.xlsx"),
        "item": _read("Item.xlsx"),
        "updated_item": _read("Updated_Item.xlsx"),
    }


def build_attraction_table(raw: dict) -> pd.DataFrame:
    """
    Updated_Item.xlsx is the master attraction list (1,698 rows).
    Its AttractionTypeId is MIXED: numeric ids for the 30 original attractions
    (looked up in Type.xlsx) and plain text (Museum, Temple ...) for the rest.
    We turn both into one clean 'AttractionType' column.
    """
    ui = raw["updated_item"].copy()
    type_map = dict(zip(raw["type"]["AttractionTypeId"].astype(str),
                        raw["type"]["AttractionType"]))
    raw_type = ui["AttractionTypeId"].astype(str).str.strip()
    ui["AttractionType"] = raw_type.map(type_map).fillna(raw_type)
    ui = ui.drop(columns="AttractionTypeId")

    # NOTE: for the 30 attractions that have reviews, AttractionCityId is 1/2/3 and
    # means Bali / Malang / Yogyakarta (all in Indonesia) - it does NOT match City.xlsx
    # (where id 1 = Douala, Cameroon). So we do NOT join to City.xlsx here.
    area_map = {1: "Bali", 2: "Malang (East Java)", 3: "Yogyakarta"}
    reviewed = ui["AttractionId"].isin(raw["item"]["AttractionId"])
    ui["AttractionArea"] = np.where(reviewed, ui["AttractionCityId"].map(area_map), "Synthetic / not reviewed")
    ui["AttractionCountry"] = np.where(reviewed, "Indonesia", "Unknown")
    return ui


def build_user_table(raw: dict) -> pd.DataFrame:
    """User -> city / country / region / continent names."""
    u = raw["user"].copy()
    u["CityId"] = u["CityId"].astype("Int64")          # 4 missing city ids stay <NA>
    # Enforce the hierarchy Country -> Region -> Continent using the lookup tables
    # (fixes 1 inconsistent region and 19 inconsistent continent ids in User.xlsx)
    # (only where the parent id is known, i.e. not the 0 = "-" placeholder)
    reg = u["CountryId"].map(raw["country"].set_index("CountryId")["RegionId"])
    u["RegionId"] = np.where((u["CountryId"] != 0) & reg.notna(), reg, u["RegionId"]).astype(int)
    cont = u["RegionId"].map(raw["region"].set_index("RegionId")["ContinentId"])
    u["ContinentId"] = np.where((u["RegionId"] != 0) & cont.notna(), cont, u["ContinentId"]).astype(int)
    city = raw["city"].rename(columns={"CityName": "UserCity"})[["CityId", "UserCity"]]
    country = raw["country"].rename(columns={"Country": "UserCountry"})[["CountryId", "UserCountry"]]
    region = raw["region"].rename(columns={"Region": "UserRegion"})[["RegionId", "UserRegion"]]
    cont = raw["continent"].rename(columns={"Continent": "UserContinent"})
    u = (u.merge(city, on="CityId", how="left")
           .merge(country, on="CountryId", how="left")
           .merge(region, on="RegionId", how="left")
           .merge(cont, on="ContinentId", how="left"))
    # '-' is the dataset's placeholder for "unknown" -> make it a proper missing value
    for c in ["UserCity", "UserCountry", "UserRegion", "UserContinent"]:
        u[c] = u[c].replace("-", np.nan)
    return u[["UserId", "UserContinent", "UserRegion", "UserCountry", "UserCity"]]


def build_master(raw: dict | None = None) -> pd.DataFrame:
    raw = raw or load_raw()
    tr = raw["transaction"].drop_duplicates().copy()

    mode = raw["mode"].rename(columns={"VisitModeId": "VisitMode_Id", "VisitMode": "VisitModeName"})
    tr = tr.merge(mode, left_on="VisitMode", right_on="VisitMode_Id", how="left").drop(columns="VisitMode_Id")
    tr = tr.drop(columns="VisitMode").rename(columns={"VisitModeName": "VisitMode"})

    df = (tr.merge(build_user_table(raw), on="UserId", how="left")
            .merge(build_attraction_table(raw), on="AttractionId", how="left"))

    df["MonthName"] = df["VisitMonth"].map(dict(zip(range(1, 13), MONTHS)))
    df["Season"] = df["VisitMonth"].map(
        {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
         6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"})
    df["Date"] = pd.to_datetime(dict(year=df["VisitYear"], month=df["VisitMonth"], day=1))
    df["Sentiment"] = pd.cut(df["Rating"], [0, 2, 3, 5], labels=["Negative (1-2)", "Neutral (3)", "Positive (4-5)"])
    df["Sentiment"] = df["Sentiment"].astype(str)
    df["SameCountry"] = np.where(df["UserCountry"].isna(), "Unknown",
                          np.where(df["UserCountry"] == df["AttractionCountry"], "Domestic", "International"))
    return df


if __name__ == "__main__":
    m = build_master()
    out = DATA_DIR / "tourism_master.csv.gz"
    m.to_csv(out, index=False, compression="gzip")
    print(m.shape, "->", out)
    print(m.head())
