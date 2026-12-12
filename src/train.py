'''STEP 4: Choose K, compare 3 Algorithms, profile segments, save the model.'''

import json
import time
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('agg') #Draw to files only(no pop-up windows)

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
    )
from src.config import (BUSINESS_K, CLEAN_CSV, FEATURES, MODEL_CARD_PATH, MODEL_DIR, PIPELINE_PATH, RANDOM_STATE, REPORTS_DIR)
from src.features import fit_transformers

def score(X, labels):
    '''Silhouette, Davies_Bouldin, Calinski-Harabasz (noise points ignored).'''
    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    if n_clusters < 2 or mask.sum() <= n_clusters:
        return np.nan, np.nan, np.nan
    return(
        silhouette_score(X[mask], labels[mask]),
        davies_bouldin_score(X[mask], labels[mask]),
        calinski_harabasz_score(X[mask], labels[mask]),
        )

def explore_k(X_pca):
    '''Try k-2..10 and save the elbow/ silhouette/ davies-bouldin plots.'''
    ks = list(range(2, 11))
    inertia, sil, dbi = [], [], []
    for k in ks:
        km = KMeans(n_clusters = k, random_state = RANDOM_STATE, n_init = 10).fit(X_pca)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X_pca, km.labels_))
        dbi.append(davies_bouldin_score(X_pca, km.labels_))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, vals, title in zip(axes, 
                               [inertia, sil, dbi], 
                               ['elbow (inertia)', 'Silhouette (higher = better)', 'Davies-Bouldin (lower = better)'],):
         ax.plot(ks, vals, 'o-')
         ax.set_title(title)
         ax.set_xlabel('k')
    plt.tight_layout()
    REPORTS_DIR.mkdir(exist_ok = True)
    plt.savefig(REPORTS_DIR/'choose_k.png', dpi = 120)
    plt.close()

    stat_best_k = ks[int(np.argmax(sil))]
    print(f'Best k by Silhouette alone: {stat_best_k}')
    print(f'Business choice: k = {BUSINESS_K} <- we use this one.')


def compare_models(X_pca):
    '''Fit KMeans, Agglomerative, and DBSCAN on the same data and score them.'''
    candidates = {'KMeans'         : KMeans(n_clusters = BUSINESS_K, random_state = RANDOM_STATE, n_init=10),
                  'Agglomerative'  : AgglomerativeClustering(n_clusters = BUSINESS_K),
                  'DBSCAN'         : DBSCAN(eps = 0.6, min_samples = 10),
                  }

    results = {}
    print(f'\n {'model': <15}{'clusters': <10}{'noise': <18}{'silhouette': <12}{'davies_b': <10}{'fit_s': <8}')

    for name, model in candidates.items():
        t0 = time.time()
        model.fit(X_pca)
        fit_s = round(time.time() - t0, 3)
        labels = model.labels_
        sil, dbi, chi = score(X_pca, labels)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        results[name] = {'model': model,
                          'labels': labels, 
                          'sil': sil, 
                          'dbi': dbi, 
                          'chi': chi}
        print(f'{name: <15}{n_clusters: <10}{n_noise:<8}{sil: <12.3f}{dbi: <10.3f}{fit_s: <8}')
    return results

def pick_best(results):
    '''Highest silhouette among models that can score a new customer (.predict).'''
    deployable = {n: r for n, r in results.items() if hasattr(r['model'], 'predict')}
    best_name = max(deployable, key = lambda n: deployable[n]['sil'])
    print(f'\nSilhouette model: {best_name} (best silhouette among deployable models)')
    return best_name, results[best_name]

def name_segments(profile: pd.DataFrame) -> dict:
    '''Turn cluster numbers into names a marketing team can use.'''
    names = {}
    for seg_id, row in profile.iterrows():
        if   row['spending_score'] > 60 and row['annual_income_k'] > 70:
            names[int(seg_id)] = 'Loyal High-Value'
        elif row['spending_score'] > 60 and row['age'] < 32:
            names[int(seg_id)] = 'Young High-Spenders'
        elif row['annual_income_k'] > 70 and row['spending_score'] < 40:
            names[int(seg_id)] = 'Affluent Low-Engagement'
        elif row['recency_days'] > 60:
            names[int(seg_id)] = 'At-Risk/Disengaged'
        else:
            names[int(seg_id)] = 'Mid-Value Active'
    return names

def run():
    df = pd.read_csv(CLEAN_CSV)
    scaler, pca, X_pca = fit_transformers(df)

    explore_k(X_pca)
    results = compare_models(X_pca)
    best_name, best = pick_best(results)
    labels = best['labels']

    #profile each segment
    profiled = df.copy()
    profiled['segment'] = labels
    profile = profiled.groupby('segment')[FEATURES].mean().round(1)
    profile['count'] = profiled.groupby('segment').size()
    print(f'\nSegment profile:\n', profile)

    segment_names = name_segments(profile)
    print("\nSegment names:", segment_names)


    #Save the bundle: Scaler + PCA + model must travel together
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({
        'scaler': scaler, 'pca': pca, 'model': best['model'],
        'model_name': best_name, 'features': FEATURES,
        'segment_names': segment_names,},
        PIPELINE_PATH,)

    card = {
        'model': best_name,
        'n_clusters': int(len(set(labels))),
        'silhouette_score':        round(float(best['sil']), 4),
        'davies_bouldin_score':    round(float(best['dbi']), 4),
        'calinski_harabasz_score': round(float(best['chi']), 2),
        'pca_components':          int(X_pca.shape[1]),
        'features':                FEATURES,
        'segment_names':     {str(k): v for k, v in segment_names.items()},
        'training_names':   int(len(df)),
        }
    MODEL_CARD_PATH.write_text(json.dumps(card, indent = 2))
    print(f'\nSaved {PIPELINE_PATH.name} and {MODEL_CARD_PATH.name} in models/')


if __name__ =='__main__':
    run()

