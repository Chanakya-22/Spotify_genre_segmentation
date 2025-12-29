import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

class SpotifyPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()
    
    def load_data(self, filepath):
        """Loads the raw dataset."""
        try:
            df = pd.read_csv(filepath)
            print(f"Data Loaded. Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading data: {e}")
            return None

    def clean_data(self, df):
        """
        Performs data pre-processing operations.
        Removes duplicates and null values.
        """
        df = df.drop_duplicates()
        df = df.dropna()
        # Drop non-numerical columns that won't help clustering (IDs, URLs)
        # Keep 'playlist_genre' and 'playlist_name' for visualization later 
        cols_to_drop = ['track_id', 'track_album_id', 'playlist_id'] 
        df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
        return df

    def scale_features(self, df, feature_cols):
        """
        Scales features so the algorithm groups comparable features correctly[cite: 4].
        """
        X = df[feature_cols]
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled