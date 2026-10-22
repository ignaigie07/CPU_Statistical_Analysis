from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / 'data' / 'raw' / 'Intel_CPUs.csv'
DEFAULT_OUTPUT = PROJECT_DIR / 'data' / 'processed' / 'cleaned_cpu.csv'

# Section 3.2's retained features, plus the two fields explicitly handled in 3.3.
RETAIN_COLUMNS = [
    'Product_Collection', 'Processor_Number', 'Vertical_Segment', 'Launch_Date', 'Lithography',
    'Recommended_Customer_Price', 'nb_of_Cores', 'nb_of_Threads',
    'Processor_Base_Frequency', 'Cache', 'Instruction_Set', 'TDP',
    'Max_Memory_Size', 'Max_nb_of_Memory_Channels', 'Max_Memory_Bandwidth',
]


def normalize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    '''Trim strings and standardize blank and NA-like values.'''
    out = df.copy()
    for col in out.select_dtypes(include=['object', 'string']).columns:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
        out[col] = out[col].replace(
            to_replace=r'(?i)^\s*(?:NA|N/A|NAN|NULL|NONE)?\s*$', value=pd.NA, regex=True
        )
    return out


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    '''Missing counts and percentages for the section 3.2 review.'''
    return pd.DataFrame({
        'Missing_Count': df.isna().sum(),
        'Missing_Percent': (df.isna().mean() * 100).round(2),
    }).sort_values('Missing_Percent', ascending=False)


def parse_price(value: object) -> float:
    '''Parse a price, using the midpoint when the source gives a range.'''
    if pd.isna(value):
        return np.nan
    text = str(value).replace('$', '').replace(',', '').strip()
    parts = re.split(r'\s*[-\u2013\u2014]\s*', text)
    try:
        return (float(parts[0]) + float(parts[1])) / 2 if len(parts) == 2 else float(text)
    except ValueError:
        return np.nan


def parse_unit(value: object, factors: dict[str, float]) -> float:
    if pd.isna(value):
        return np.nan
    match = re.fullmatch(r'\s*([\d,]+(?:\.\d+)?)\s*([A-Za-z/]+)\s*', str(value))
    if not match:
        return np.nan
    unit = match.group(2).upper()
    factor = factors.get(unit)
    return float(match.group(1).replace(',', '')) * factor if factor is not None else np.nan


def parse_cache_size_kb(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.match(r'^\s*([\d,]+(?:\.\d+)?)\s*(KB|MB|GB)\b', str(value), re.I)
    if not match:
        return np.nan
    factor = {'KB': 1, 'MB': 1024, 'GB': 1024 * 1024}[match.group(2).upper()]
    return float(match.group(1).replace(',', '')) * factor


def parse_collection(value: object) -> object:
    '''Collapse detailed collection names into the families listed in section 3.3.'''
    if pd.isna(value):
        return pd.NA
    text = str(value).casefold()
    families = ['Celeron', 'Pentium', 'Quark', 'Atom', 'Itanium', 'Xeon', 'Core']
    family = next((name for name in families if name.casefold() in text), None)
    if family is None:
        return 'Other'
    return f'Legacy {family}' if 'legacy' in text else family


def is_atom_c_series(value: object) -> bool:
    '''Match only the C Series collection, tolerating damaged trademark characters.'''
    if pd.isna(value):
        return False
    normalized = re.sub(r'[^a-z0-9]+', ' ', str(value).casefold()).strip()
    return normalized == 'intel atom processor c series'


def extract_year(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"(\d{2})\s*$", str(value))
    if not match:
        return np.nan
    short_year = int(match.group(1))
    return 2000 + short_year if short_year <= 26 else 1900 + short_year


def impute_median(df: pd.DataFrame, column: str, group_levels: list[list[str]]) -> None:
    '''Use the report's groups, then broader medians only when a group has no values.'''
    for keys in group_levels:
        missing = df[column].isna()
        if not missing.any():
            return
        medians = df.groupby(keys, dropna=False)[column].transform('median')
        df.loc[missing, column] = medians.loc[missing]
    missing = df[column].isna()
    if missing.any():
        df.loc[missing, column] = df[column].median()


def impute_price_by_nearest_collection(df: pd.DataFrame) -> None:
    '''Average the nearest available price on either side in original row order.'''
    price = df['Recommended_Customer_Price'].copy()
    for _, indices in df.groupby('Product_Collection', dropna=False, sort=False).groups.items():
        valid = price.loc[indices].dropna().sort_index()
        for index in price.loc[indices][price.loc[indices].isna()].index:
            before = valid.loc[valid.index < index]
            after = valid.loc[valid.index > index]
            if not before.empty and not after.empty:
                price.loc[index] = (before.iloc[-1] + after.iloc[0]) / 2
            elif not before.empty:
                price.loc[index] = before.iloc[-1]
            elif not after.empty:
                price.loc[index] = after.iloc[0]
    if price.isna().any():
        price.loc[price.isna()] = price.median()
    df['Recommended_Customer_Price'] = price


def clean_cpu(raw: pd.DataFrame) -> pd.DataFrame:
    '''Apply preprocessing and remove exact duplicate source records before projection.'''
    df = normalize_missing_values(raw.drop_duplicates())
    missing_columns = [col for col in RETAIN_COLUMNS if col not in df.columns]
    if missing_columns:
        raise KeyError(f'Missing required source columns: {missing_columns}')
    df = df[RETAIN_COLUMNS].copy()
    df['Is_Atom_C_Series'] = df['Product_Collection'].map(is_atom_c_series).astype(bool)
    df['Product_Collection'] = df['Product_Collection'].map(parse_collection)
    df['Year'] = df['Launch_Date'].map(extract_year)
    # The report filters rows without a launch year and rows without TDP.
    df = df.loc[df['Year'].notna()].copy()
    df['Year'] = df['Year'].astype('int64')

    df['Lithography'] = df['Lithography'].map(lambda x: parse_unit(x, {'NM': 1}))
    df['Recommended_Customer_Price'] = df['Recommended_Customer_Price'].map(parse_price)
    df['nb_of_Cores'] = pd.to_numeric(df['nb_of_Cores'], errors='coerce')
    df['nb_of_Threads'] = pd.to_numeric(df['nb_of_Threads'], errors='coerce')
    df['Processor_Base_Frequency'] = df['Processor_Base_Frequency'].map(
        lambda x: parse_unit(x, {'MHZ': 1, 'GHZ': 1000})
    )
    df['Cache_Size_KB'] = df['Cache'].map(parse_cache_size_kb)
    df['Cache_Type'] = df['Cache'].map(
        lambda x: (m.group(1) if (m := re.search(r'\b(SmartCache|L[123])\b', str(x), re.I)) else pd.NA)
        if pd.notna(x) else pd.NA
    )
    df['Instruction_Set'] = df['Instruction_Set'].map(
        lambda x: re.sub(r'[^\w\s]', '', str(x)).strip() if pd.notna(x) else pd.NA
    )
    df['TDP'] = df['TDP'].map(lambda x: parse_unit(x, {'W': 1}))
    df['Max_Memory_Size'] = df['Max_Memory_Size'].map(
        lambda x: parse_unit(x, {'MB': 1 / 1024, 'GB': 1, 'TB': 1024})
    )
    df['Max_nb_of_Memory_Channels'] = pd.to_numeric(
        df['Max_nb_of_Memory_Channels'], errors='coerce'
    )
    df['Max_Memory_Bandwidth'] = df['Max_Memory_Bandwidth'].map(
        lambda x: parse_unit(x, {'GB/S': 1})
    )
    df = df.loc[df['TDP'].notna()].copy()
    # Drop rows missing both useful Cache components, but retain Atom C Series
    # records whose size is present and whose source simply omits the cache type.
    cache_complete = df['Cache_Size_KB'].notna() & df['Cache_Type'].notna()
    atom_c_with_size = df['Is_Atom_C_Series'] & df['Cache_Size_KB'].notna()
    df = df.loc[cache_complete | atom_c_with_size].copy()
    df.loc[df['Is_Atom_C_Series'] & df['Cache_Type'].isna(), 'Cache_Type'] = 'Unspecified'

    # Numeric missing-value rules from section 3.3.
    impute_median(df, 'Lithography', [['Product_Collection', 'Year'], ['Product_Collection']])
    impute_median(df, 'nb_of_Threads', [['Product_Collection']])
    impute_median(df, 'Processor_Base_Frequency', [['Vertical_Segment']])
    impute_median(df, 'Max_Memory_Size', [
        ['Product_Collection', 'Vertical_Segment', 'Year'],
        ['Product_Collection', 'Vertical_Segment'], ['Product_Collection'],
    ])
    impute_median(df, 'Max_nb_of_Memory_Channels', [['Product_Collection', 'Vertical_Segment']])
    impute_median(df, 'Max_Memory_Bandwidth', [['Product_Collection', 'Vertical_Segment']])

    # Instruction_Set is categorical; use its collection-specific mode.
    for _, indices in df.groupby('Product_Collection', dropna=False, sort=False).groups.items():
        mode = df.loc[indices, 'Instruction_Set'].mode(dropna=True)
        if not mode.empty:
            missing = df.loc[indices, 'Instruction_Set'].isna()
            df.loc[indices[missing], 'Instruction_Set'] = mode.iloc[0]

    impute_price_by_nearest_collection(df)
    df['Normalized_Cache'] = np.log1p(df['Cache_Size_KB'])
    df['Max_Memory_Size_Log'] = np.log1p(df['Max_Memory_Size'])
    df = df.drop(columns=['Cache'])
    # Remove rows that became identical after the retained feature projection.
    return df.drop_duplicates().reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='CPU preprocessing for report sections 3.1?3.3')
    parser.add_argument('--input', default=str(DEFAULT_INPUT))
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    raw = pd.read_csv(args.input, keep_default_na=False)
    print('Raw shape:', raw.shape)
    print('Missing-value summary (%):')
    print(missing_summary(normalize_missing_values(raw)).to_string())
    cleaned = clean_cpu(raw)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False)
    print('Preprocessed shape:', cleaned.shape)
    print('Exact duplicate source rows removed:', int(raw.duplicated().sum()))
    print('Duplicate output rows:', int(cleaned.duplicated().sum()))
    print('Atom C Series rows:', int(cleaned['Is_Atom_C_Series'].sum()))
    print('Saved:', output)


if __name__ == '__main__':
    main()
