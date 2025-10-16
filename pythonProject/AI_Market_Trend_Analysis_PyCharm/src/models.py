# import pandas as pd
# from sklearn.cluster import KMeans
# from sklearn.preprocessing import StandardScaler
# import joblib
# import os
#
# def run_clustering(df, n_clusters=8, features=None, save_model_path='models/kmeans_products.joblib'):
#     os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
#     if features is None:
#         features = ['price_final','rating','rating_count']
#     use = [f for f in features if f in df.columns]
#     X = df[use].fillna(0).copy()
#     scaler = StandardScaler()
#     Xs = scaler.fit_transform(X)
#     kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
#     labels = kmeans.fit_predict(Xs)
#     df['cluster'] = labels
#     joblib.dump({'kmeans':kmeans, 'scaler':scaler, 'features':use}, save_model_path)
#     print(f"Saved clustering model to {save_model_path}")
#     return df, kmeans, scaler


import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib
import os


def run_clustering(df, n_clusters=8, features=None, save_model_path='models/kmeans_products.joblib'):
    os.makedirs(os.path.dirname(save_model_path), exist_ok=True)
    if features is None:
        features = ['price_final', 'rating', 'rating_count']

    use = [f for f in features if f in df.columns]

    # Clean numeric columns (remove commas, convert to float)
    for col in use:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(',', '', regex=False)
            .str.replace('₹', '', regex=False)
        )
        df[col] = pd.to_numeric(df[col], errors='coerce')

    X = df[use].fillna(0).copy()
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(Xs)
    df['cluster'] = labels

    joblib.dump({'kmeans': kmeans, 'scaler': scaler, 'features': use}, save_model_path)
    print(f"Saved clustering model to {save_model_path}")

    return df, kmeans, scaler
def explain_clusters(kmeans, scaler, features):
    """Return cluster centers in original scale for explainability."""
    centers_scaled = kmeans.cluster_centers_
    centers = scaler.inverse_transform(centers_scaled)
    cluster_df = pd.DataFrame(centers, columns=features)
    cluster_df.index = [f"Cluster {i}" for i in range(len(cluster_df))]
    return cluster_df

