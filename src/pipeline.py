'''Run the whole workflow: ingest -> clean -> train'''

from src import ingest, clean, train

def main():
    print('=== STEP 1: INGEST ===')
    ingest.ingest()
    print('=== STEP 2: CLEAN ===')
    clean.run()
    print('=== STEP 3: TRAIN ===')
    train.run()
    print('\nDone. Model is in models/pipeline.joblib.')

if __name__ == '__main__':
    main()