''' Central Settings. Every other file imports from here.'''

import os
from pathlib import Path

#------------------------------------------------Folders--------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = BASE_DIR/ 'data'
MODEL_DIR   = BASE_DIR/'model'
REPORTS_DIR = BASE_DIR/'reports'

#---------------------------------------------Google Sheet------------------------------------------
# Paste the long ID from your sheet's URL (between/d/ and /edit)
''' https://docs.google.com/spreadsheets/d/1xY2q--gjEaa7W0OklLQs3P6AaWFvOF9yP-QZttrENgU/edit?gid=529688127#gid=529688127 '''

SHEET_ID  = os.getenv('SHEET_ID', '1xY2q--gjEaa7W0OklLQs3P6AaWFvOF9yP-QZttrENgU')
SHEET_GID = os.getenv('SHEET_GID', '529688127')
SHEET_CSV_URL = (
    f'https://docs.google.com/spreadsheets/d/{SHEET_ID}/export'
    f'?format=csv&gid={SHEET_GID}'
)

#--------------------------------------------FILE PATH----------------------------------------------

RAW_CSV         = DATA_DIR/ 'customers.csv'
CLEAN_CSV       = DATA_DIR/ 'customers_clean.csv'
PIPELINE_PATH   = MODEL_DIR/'pipeline.joblib'
MODEL_CARD_PATH = MODEL_DIR/ 'model_card.json'

#-------------------------------------------MODELLING CHOICES---------------------------------------

ID_COL   = 'customer_id'
FEATURES = [
    'age', 'annual_income_k', 'spending_score', 'recency_days', 'purchase_frequency', 'membership_years',
    ]
EXPECTED_COLUMNS = [ID_COL, 'gender'] + FEATURES
PCA_VARIANCE =  0.90
BUSINESS_K = 5
RANDOM_STATE = 42