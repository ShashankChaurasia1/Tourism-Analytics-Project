from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

WORKBOOKS = {
    "Transaction": "Transaction.xlsx",
    "User": "User.xlsx",
    "City": "City.xlsx",
    "Region": "Region.xlsx",
    "Continent": "Continent.xlsx",
    "Country": "Country.xlsx",
    "Type": "Type.xlsx",
    "Mode": "Mode.xlsx",
    "Item": "Updated_Item.xlsx",
}


def _canonical_id(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    if not text:
        return pd.NA
    try:
        numeric = float(text)
        if math.isfinite(numeric) and numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text


def _normalize_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame:
            frame[column] = frame[column].map(_canonical_id).astype("string")
    return frame


def _require(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(
            f"{label} workbook is missing columns: {', '.join(sorted(missing))}"
        )


def _left_join(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: str,
    right_on: str,
    right_columns: list[str],
) -> pd.DataFrame:
    selected = right[[right_on, *right_columns]].drop_duplicates(right_on)
    return left.merge(
        selected,
        left_on=left_on,
        right_on=right_on,
        how="left",
        validate="many_to_one",
    )


def build_consolidated_data(source_dir: Path, output_path: Path) -> pd.DataFrame:
    """Clean the nine workbook sources and write the consolidated CSV."""
    missing_files = [
        str(source_dir / filename)
        for filename in WORKBOOKS.values()
        if not (source_dir / filename).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing required Excel workbooks:\n- " + "\n- ".join(missing_files)
        )

    tables = {
        name: pd.read_excel(source_dir / filename)
        for name, filename in WORKBOOKS.items()
    }
    tables = {
        name: table.drop_duplicates().copy()
        for name, table in tables.items()
    }

    _require(
        tables["Transaction"],
        {"UserId", "AttractionId", "Rating", "VisitYear", "VisitMonth", "VisitMode"},
        "Transaction",
    )
    _require(tables["User"], {"UserId", "CityId", "CountryId", "RegionId", "ContinentId"}, "User")
    _require(tables["City"], {"CityId", "CityName", "CountryId"}, "City")
    _require(tables["Country"], {"CountryId", "Country"}, "Country")
    _require(tables["Region"], {"RegionId", "Region"}, "Region")
    _require(tables["Continent"], {"ContinentId", "Continent"}, "Continent")
    _require(tables["Mode"], {"VisitModeId", "VisitMode"}, "Mode")
    _require(tables["Type"], {"AttractionTypeId", "AttractionType"}, "Type")
    _require(
        tables["Item"],
        {"AttractionId", "Attraction", "AttractionCityId", "AttractionTypeId"},
        "Updated_Item",
    )

    tables["Transaction"] = _normalize_columns(
        tables["Transaction"], ["UserId", "AttractionId", "VisitMode"]
    )
    tables["User"] = _normalize_columns(
        tables["User"], ["UserId", "CityId", "CountryId", "RegionId", "ContinentId"]
    )
    tables["City"] = _normalize_columns(
        tables["City"], ["CityId", "CountryId"]
    )
    tables["Country"] = _normalize_columns(tables["Country"], ["CountryId"])
    tables["Region"] = _normalize_columns(tables["Region"], ["RegionId"])
    tables["Continent"] = _normalize_columns(tables["Continent"], ["ContinentId"])
    tables["Mode"] = _normalize_columns(tables["Mode"], ["VisitModeId"])
    tables["Type"] = _normalize_columns(tables["Type"], ["AttractionTypeId"])
    tables["Item"] = _normalize_columns(
        tables["Item"], ["AttractionId", "AttractionCityId", "AttractionTypeId"]
    )

    transactions = tables["Transaction"].copy()
    transactions["Rating"] = pd.to_numeric(transactions["Rating"], errors="coerce")
    transactions["VisitMonth"] = pd.to_numeric(
        transactions["VisitMonth"], errors="coerce"
    )
    transactions["VisitYear"] = pd.to_numeric(
        transactions["VisitYear"], errors="coerce"
    )
    valid = (
        transactions["Rating"].between(1, 5)
        & transactions["VisitMonth"].between(1, 12)
        & transactions["UserId"].notna()
        & transactions["AttractionId"].notna()
    )
    rejected = int((~valid).sum())
    transactions = transactions[valid].copy()
    if "TransactionId" in transactions:
        transactions = transactions.drop_duplicates("TransactionId")
    if transactions.empty:
        raise ValueError("No valid transactions remain after data validation.")
    logging.info("Removed %s invalid or incomplete transactions.", rejected)

    users = tables["User"].copy()
    cities = tables["City"]
    countries = tables["Country"]
    regions = tables["Region"]
    continents = tables["Continent"]

    users = _left_join(
        users,
        cities,
        left_on="CityId",
        right_on="CityId",
        right_columns=["CityName"],
    ).rename(columns={"CityName": "UserCity"})
    users = _left_join(
        users,
        countries,
        left_on="CountryId",
        right_on="CountryId",
        right_columns=["Country"],
    ).rename(columns={"Country": "UserCountry"})
    users = _left_join(
        users,
        regions,
        left_on="RegionId",
        right_on="RegionId",
        right_columns=["Region"],
    ).rename(columns={"Region": "UserRegion"})
    users = _left_join(
        users,
        continents,
        left_on="ContinentId",
        right_on="ContinentId",
        right_columns=["Continent"],
    ).rename(columns={"Continent": "UserContinent"})

    items = tables["Item"].copy()
    item_city = cities.rename(
        columns={
            "CityId": "AttractionCityId",
            "CityName": "AttractionCity",
            "CountryId": "AttractionCountryId",
        }
    )
    items = _left_join(
        items,
        item_city,
        left_on="AttractionCityId",
        right_on="AttractionCityId",
        right_columns=["AttractionCity", "AttractionCountryId"],
    )
    country_for_items = countries.rename(
        columns={
            "CountryId": "AttractionCountryId",
            "Country": "AttractionCountry",
        }
    )
    items = _left_join(
        items,
        country_for_items,
        left_on="AttractionCountryId",
        right_on="AttractionCountryId",
        right_columns=["AttractionCountry"],
    )
    type_mapping = {
        _canonical_id(key): value
        for key, value in zip(
            tables["Type"]["AttractionTypeId"],
            tables["Type"]["AttractionType"],
        )
    }
    items["AttractionTypeName"] = (
        items["AttractionTypeId"].map(type_mapping).fillna("Unknown")
    )
    if "AttractionType" in items:
        items["AttractionTypeName"] = items["AttractionTypeName"].where(
            items["AttractionTypeName"].ne("Unknown"),
            items["AttractionType"].astype("string"),
        )

    mode_table = tables["Mode"].rename(
        columns={"VisitMode": "VisitModeName"}
    )
    transactions = transactions.rename(columns={"VisitMode": "VisitModeId"})
    transactions = _left_join(
        transactions,
        mode_table,
        left_on="VisitModeId",
        right_on="VisitModeId",
        right_columns=["VisitModeName"],
    )
    consolidated = _left_join(
        transactions,
        users,
        left_on="UserId",
        right_on="UserId",
        right_columns=[
            column
            for column in [
                "UserCity",
                "UserCountry",
                "UserRegion",
                "UserContinent",
            ]
            if column in users
        ],
    )
    consolidated = _left_join(
        consolidated,
        items,
        left_on="AttractionId",
        right_on="AttractionId",
        right_columns=[
            column
            for column in [
                "Attraction",
                "AttractionCity",
                "AttractionCountry",
                "AttractionTypeName",
            ]
            if column in items
        ],
    )

    for column in [
        "VisitModeName",
        "Attraction",
        "AttractionTypeName",
        "UserCountry",
        "AttractionCountry",
    ]:
        if column not in consolidated:
            consolidated[column] = "Unknown"
        consolidated[column] = (
            consolidated[column].astype("string").fillna("Unknown")
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    consolidated.to_csv(output_path, index=False)
    logging.info(
        "Wrote %s rows and %s columns to %s.",
        f"{len(consolidated):,}",
        len(consolidated.columns),
        output_path,
    )
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the tourism consolidated CSV from the nine Excel files."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data") / "raw",
        help="Folder containing the nine original Excel workbooks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data") / "Tourism_Consolidated.csv",
        help="Destination CSV path.",
    )
    arguments = parser.parse_args()
    build_consolidated_data(arguments.source_dir, arguments.output)


if __name__ == "__main__":
    main()
