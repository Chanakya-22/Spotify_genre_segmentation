from sklearn.cluster import KMeans

class SpotifyModel:
    def __init__(self, n_clusters=6):
        # Initializing the model to group comparable features [cite: 4]
        self.model = KMeans(n_clusters=n_clusters, random_state=42)
    
    def train_predict(self, X_scaled, df):
        """
        Build your model and show your final result[cite: 11].
        """
        # Fit the model
        clusters = self.model.fit_predict(X_scaled)
        
        # Assign cluster labels back to the dataframe
        df['cluster_label'] = clusters
        return df