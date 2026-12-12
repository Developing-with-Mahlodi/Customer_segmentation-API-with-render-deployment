''' STEP 1: Download the google sheets and then save it as a csv file. '''

import pandas as pd
from src.config import DATA_DIR, EXPECTED_COLUMNS, RAW_CSV, SHEET_CSV_URL, SHEET_ID

def ingest(): 
    if SHEET_ID.startswith('PASTE'):
        raise SystemExit('SHEET_ID is not set.Open src/config.py and paste your start sheet ID.')
    print('Download the google sheet')

    try:
        df = pd.read_csv(SHEET_CSV_URL)
    except Exception as err:
        raise SystemExit(f"Could not read the sheet: {err}\n"
                        "Check that starting is set to 'Anyone with the link' (viewer).")

    missing = [ c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit (f" Sheet is missing columns: {missing}")
    DATA_DIR.mkdir(exist_ok  = True)
    df.to_csv(RAW_CSV, index = False)
    print(f"Saved {len(df)} rows x {df.shape[1]} columns -> {RAW_CSV}")
    return df
if __name__ == '__main__':
    ingest() 