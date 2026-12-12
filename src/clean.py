''' STEP 2: Fix duplicates, missing values, and outliers '''


import pandas as pd
from src.config import CLEAN_CSV, ID_COL, RAW_CSV

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Duplicates: same customer details repeated under a different ID.
    before = len(df)
    df = df.drop_duplicates(subset = [ c for c in df.columns if c != ID_COL])
    print(f'Dropped {before - len(df)} duplicates rows')

    # 2. Mssing income: using median
    median_income = df['annual_income_k'].median()
    n_missing     = int(df['annual_income_k'].isna().sum())
    df['annual_income_k'] = df['annual_income_k'].fillna(median_income)
    print(f'Filled (n_missing) missing income with the median ({median_income:.2f})')

    # 3. Outliers: cap at the 99.5th percentile instead of deleting rows
    cap = df['annual_income_k'].quantile(0.995)
    n_capped = int((df['annual_income_k'] > cap).sum())
    df['annual_income_k'] = df['annual_income_k'].clip(upper = cap)
    print(f'Capped {n_capped} extreme income at {cap:.2f}')
    return df

def run() -> pd.DataFrame:
    df = clean(pd.read_csv(RAW_CSV))
    df.to_csv(CLEAN_CSV, index = False)
    print(f'Saved clean data {df.shape} -> {CLEAN_CSV}')
    return df
if __name__ == '__main__':
    run()