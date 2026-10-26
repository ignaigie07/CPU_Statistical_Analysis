from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data" / "raw" / "Intel_CPUs.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "data" / "processed" / "cleaned_cpu.csv"

# Common-data fields required by the four research problems. Missing values in
# these fields are retained; each analysis creates its own complete-case subset.
RETAIN_COLUMNS = [
    "Product_Collection",
    "Processor_Number",
    "Vertical_Segment",
    "Status",
    "Launch_Date",
    "Lithography",
    "Recommended_Customer_Price",
    "nb_of_Cores",
    "nb_of_Threads",
    "Processor_Base_Frequency",
    "Max_Turbo_Frequency",
    "Cache",
    "Instruction_Set",
    "TDP",
    "Max_Memory_Size",
    "Max_nb_of_Memory_Channels",
    "Max_Memory_Bandwidth",
]

ANOVA_FAMILIES = ["Atom", "Celeron", "Pentium", "Core", "Xeon"]


def normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Trim strings and standardize blank and common NA-like values."""
    out = df.copy()
    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        out[col] = out[col].replace(
            to_replace=r"(?i)^\s*(?:NA|N/A|NAN|NULL|NONE)?\s*$",
            value=pd.NA,
            regex=True,
        )
    return out


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages."""
    return pd.DataFrame(
        {
            "Missing_Count": df.isna().sum(),
            "Missing_Percent": (df.isna().mean() * 100).round(2),
        }
    ).sort_values("Missing_Percent", ascending=False)


def parse_price(value: object) -> float:
    """Parse observed price; represent an observed range by its midpoint."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace("$", "").replace(",", "").strip()
    parts = re.split(r"\s*[-\u2013\u2014]\s*", text)
    try:
        if len(parts) == 2:
            return (float(parts[0]) + float(parts[1])) / 2
        return float(text)
    except (TypeError, ValueError):
        return np.nan


def parse_unit(value: object, factors: dict[str, float]) -> float:
    """Parse one numeric value with a required unit and convert by factor."""
    if pd.isna(value):
        return np.nan
    match = re.fullmatch(r"\s*([\d,]+(?:\.\d+)?)\s*([A-Za-z/]+)\s*", str(value))
    if not match:
        return np.nan
    factor = factors.get(match.group(2).upper())
    if factor is None:
        return np.nan
    return float(match.group(1).replace(",", "")) * factor


def parse_cache_size_kb(value: object) -> float:
    """Parse cache size independently of whether a cache type is present."""
    if pd.isna(value):
        return np.nan
    match = re.match(r"^\s*([\d,]+(?:\.\d+)?)\s*(KB|MB|GB)\b", str(value), re.I)
    if not match:
        return np.nan
    factor = {"KB": 1, "MB": 1024, "GB": 1024 * 1024}[match.group(2).upper()]
    return float(match.group(1).replace(",", "")) * factor


def parse_cache_type(value: object) -> object:
    """Recognize documented cache types; use a safe fallback for size-only values."""
    if pd.isna(value):
        return pd.NA
    text = str(value)
    if re.search(r"\bSmartCache\b", text, re.I):
        return "SmartCache"
    if re.search(r"\bLast\s+Level\s+Cache\b", text, re.I):
        return "Last Level Cache"
    level = re.search(r"\b(L[123])\b", text, re.I)
    if level:
        return level.group(1).upper()
    return "Unspecified" if not np.isnan(parse_cache_size_kb(value)) else pd.NA


def product_family(value: object) -> str:
    """Map detailed collections, including legacy variants, to ANOVA families."""
    if pd.isna(value):
        return "Other"
    text = str(value).casefold()
    for family in ANOVA_FAMILIES:
        if family.casefold() in text:
            return family
    return "Other"


def normalize_product_collection(value: object) -> str:
    """Reduce the detailed collection to the regression categories."""
    if pd.isna(value):
        return "Other"
    text = str(value).casefold()
    categories = ["Celeron", "Pentium", "Quark", "Atom", "Itanium", "Xeon", "Core"]
    category = next((name for name in categories if name.casefold() in text), None)
    if category is None:
        return "Other"
    return f"Legacy {category}" if "legacy" in text else category


def is_atom_c_series(value: object) -> bool:
    """Match only the actual Intel Atom Processor C Series collection."""
    if pd.isna(value):
        return False
    normalized = re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()
    return normalized == "intel atom processor c series"


def extract_year(value: object) -> float:
    """Extract a four-digit or apostrophe-prefixed two-digit launch year."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    full_year = re.search(r"\b((?:19|20)\d{2})\b", text)
    if full_year:
        return float(full_year.group(1))
    short_year = re.search(r"['\u2019](\d{2})\s*$", text)
    if not short_year:
        return np.nan
    year = int(short_year.group(1))
    return float(2000 + year if year <= 26 else 1900 + year)


def instruction_set_bits(value: object) -> float:
    """Derive bit width while preserving the cleaned categorical source field."""
    if pd.isna(value):
        return np.nan
    match = re.search(r"\b(32|64)\s*-?\s*bit\b", str(value), re.I)
    return float(match.group(1)) if match else np.nan


def clean_cpu(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the broad common dataset without target imputation or over-filtering."""
    # Normalize before duplicate detection so whitespace/missing-token variants
    # are treated consistently. This is the only source-row filtering step.
    df = normalize_missing_values(raw).drop_duplicates().copy()
    missing_columns = [col for col in RETAIN_COLUMNS if col not in df.columns]
    if missing_columns:
        raise KeyError(f"Missing required source columns: {missing_columns}")
    df = df[RETAIN_COLUMNS].copy()

    # Derive group variables before replacing source text with numeric values.
    df["Is_Atom_C_Series"] = df["Product_Collection"].map(is_atom_c_series).astype(bool)
    df["Product_Collection_Normalized"] = df["Product_Collection"].map(
        normalize_product_collection
    )
    df["Product_Family"] = df["Product_Collection"].map(product_family)
    df["Year"] = df["Launch_Date"].map(extract_year).astype("Int64")
    df["Lithography"] = df["Lithography"].map(lambda x: parse_unit(x, {"NM": 1}))
    df["Lithography_Group"] = pd.Series(pd.NA, index=df.index, dtype="string")
    observed_lithography = df["Lithography"].notna()
    df.loc[observed_lithography & (df["Lithography"] < 32), "Lithography_Group"] = "< 32 nm"
    df.loc[observed_lithography & (df["Lithography"] >= 32), "Lithography_Group"] = ">= 32 nm"

    # Price is parsed only. Genuinely missing source prices remain missing.
    df["Recommended_Customer_Price"] = df["Recommended_Customer_Price"].map(parse_price)
    df["nb_of_Cores"] = pd.to_numeric(df["nb_of_Cores"], errors="coerce").astype("Int64")
    df["nb_of_Threads"] = pd.to_numeric(df["nb_of_Threads"], errors="coerce").astype("Int64")

    # Frequencies use GHz throughout.
    frequency_factors = {"MHZ": 0.001, "GHZ": 1}
    df["Processor_Base_Frequency"] = df["Processor_Base_Frequency"].map(
        lambda x: parse_unit(x, frequency_factors)
    )
    df["Max_Turbo_Frequency"] = df["Max_Turbo_Frequency"].map(
        lambda x: parse_unit(x, frequency_factors)
    )

    df["Cache_Size_KB"] = df["Cache"].map(parse_cache_size_kb)
    df["Cache_Type"] = df["Cache"].map(parse_cache_type).astype("string")
    df["Instruction_Set"] = df["Instruction_Set"].map(
        lambda x: re.sub(r"[^\w\s-]", "", str(x)).strip() if pd.notna(x) else pd.NA
    ).astype("string")
    df["Instruction_Set_Bits"] = df["Instruction_Set"].map(instruction_set_bits).astype("Int64")
    df["TDP"] = df["TDP"].map(lambda x: parse_unit(x, {"W": 1}))
    df["Max_Memory_Size"] = df["Max_Memory_Size"].map(
        lambda x: parse_unit(x, {"MB": 1 / 1024, "GB": 1, "TB": 1024})
    )
    df["Max_nb_of_Memory_Channels"] = pd.to_numeric(
        df["Max_nb_of_Memory_Channels"], errors="coerce"
    ).astype("Int64")
    df["Max_Memory_Bandwidth"] = df["Max_Memory_Bandwidth"].map(
        lambda x: parse_unit(x, {"GB/S": 1})
    )

    # Logs are deterministic conveniences, not imputations.
    df["Normalized_Cache"] = np.log1p(df["Cache_Size_KB"])
    df["Max_Memory_Size_Log"] = np.log1p(df["Max_Memory_Size"])
    df = df.drop(columns=["Cache"])

    # Do not remove transformed duplicates here: distinct source records may
    # become identical only because distinguishing raw columns were not retained.
    return df.reset_index(drop=True)


def validation_summary(raw: pd.DataFrame, cleaned: pd.DataFrame) -> dict[str, object]:
    """Compute the checklist metrics used by CLI, notebook, and tests."""
    normalized_raw = normalize_missing_values(raw)
    source_unique = normalized_raw.drop_duplicates()
    raw_atom_c = normalized_raw["Product_Collection"].map(is_atom_c_series)
    atom_c = cleaned["Is_Atom_C_Series"]
    priced_lithography = cleaned.dropna(
        subset=["Lithography", "Recommended_Customer_Price"]
    )
    anova = cleaned.loc[cleaned["Product_Family"].isin(ANOVA_FAMILIES)].dropna(
        subset=["Recommended_Customer_Price"]
    )
    return {
        "raw_shape": raw.shape,
        "processed_shape": cleaned.shape,
        "raw_duplicates": int(normalized_raw.duplicated().sum()),
        "processed_duplicates": int(cleaned.duplicated().sum()),
        "rows_removed_source_duplicates": int(len(normalized_raw) - len(source_unique)),
        "rows_removed_after_source_dedup": int(len(source_unique) - len(cleaned)),
        "raw_atom_c_rows": int(raw_atom_c.sum()),
        "atom_c_rows": int(atom_c.sum()),
        "atom_c_valid_turbo": int(cleaned.loc[atom_c, "Max_Turbo_Frequency"].notna().sum()),
        "price_missing": int(cleaned["Recommended_Customer_Price"].isna().sum()),
        "lithography_group_price_counts": priced_lithography["Lithography_Group"]
        .value_counts()
        .reindex(["< 32 nm", ">= 32 nm"], fill_value=0)
        .to_dict(),
        "anova_family_price_counts": anova["Product_Family"]
        .value_counts()
        .reindex(ANOVA_FAMILIES, fill_value=0)
        .to_dict(),
        "product_collection_unique_count": int(cleaned["Product_Collection"].nunique()),
        "product_collection_normalized_counts": cleaned["Product_Collection_Normalized"]
        .value_counts()
        .to_dict(),
        "product_family_counts": cleaned["Product_Family"].value_counts().to_dict(),
        "regression_target_rows": int(cleaned["Recommended_Customer_Price"].notna().sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the common Intel CPU dataset")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    raw = pd.read_csv(args.input, keep_default_na=False)
    cleaned = clean_cpu(raw)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False)

    summary = validation_summary(raw, cleaned)
    print("Raw shape:", summary["raw_shape"])
    print("Processed shape:", summary["processed_shape"])
    print("Raw duplicates:", summary["raw_duplicates"])
    print("Processed duplicates:", summary["processed_duplicates"])
    print("Rows removed globally:")
    print("- exact normalized source duplicates:", summary["rows_removed_source_duplicates"])
    print("- rows removed after source dedup:", summary["rows_removed_after_source_dedup"])
    print("Product Collection unique count:", summary["product_collection_unique_count"])
    print(
        "Product Collection Normalized counts:",
        summary["product_collection_normalized_counts"],
    )
    print("Product Family counts:", summary["product_family_counts"])
    print("Atom C Series rows:", summary["atom_c_rows"])
    print("Atom C Series with valid Turbo:", summary["atom_c_valid_turbo"])
    print("Price missing in common cleaned dataset:", summary["price_missing"])
    print("ANOVA family counts with observed Price:", summary["anova_family_price_counts"])
    print(
        "Lithography group counts with observed Price:",
        summary["lithography_group_price_counts"],
    )
    print("Regression target rows available:", summary["regression_target_rows"])
    print("Saved:", output)


if __name__ == "__main__":
    main()
