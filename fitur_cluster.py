import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


class TambahCluster(BaseEstimator, TransformerMixin):
    # Melatih K-Means dari data saat fit, lalu menambahkan fitur cluster ke data.
    # mode="label": kolom cluster_0..k-1 (one-hot); mode="jarak": jarak ke tiap pusat cluster.
    def __init__(self, fitur_kmeans, k=5, mode="label", random_state=42):
        self.fitur_kmeans, self.k, self.mode, self.random_state = fitur_kmeans, k, mode, random_state

    def fit(self, X, y=None):
        Xk = X[list(self.fitur_kmeans)]
        self.pra_ = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xk)
        self.kmeans_ = KMeans(n_clusters=self.k, n_init=10, random_state=self.random_state).fit(self.pra_.transform(Xk))
        return self

    def segmen(self, X):
        return self.kmeans_.predict(self.pra_.transform(X[list(self.fitur_kmeans)]))

    def transform(self, X):
        X = X.copy()
        Z = self.pra_.transform(X[list(self.fitur_kmeans)])
        if self.mode == "jarak":
            for i, kolom in enumerate(self.kmeans_.transform(Z).T):
                X[f"jarak_{i}"] = kolom
        else:
            label = self.kmeans_.predict(Z)
            for i in range(self.k):
                X[f"cluster_{i}"] = (label == i).astype(int)
        return X
