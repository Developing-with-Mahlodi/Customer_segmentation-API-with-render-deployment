'''STEP 3: Scale the features, then compress them with PCA.'''

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from src.config import FEATURES, PCA_VARIANCE, RANDOM_STATE

def fit_transformers(df: pd.DataFrame):
    X        = df[FEATURES]
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    pca   = PCA(n_components = PCA_VARIANCE, random_state = RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)

    print(f'PCA: {X.shape[1]} features -> {X_pca.shape[1]} components'
          f'{pca.explained_variance_ratio_.sum()} variance kept'
          )
    return scaler, pca, X_pca