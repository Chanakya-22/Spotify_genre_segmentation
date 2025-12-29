from src.preprocessor import SpotifyPreprocessor
from src.visualization import SpotifyVisualizer
from src.clustering import SpotifyModel

# Define the numerical features for clustering
# These define the "auditory properties" mentioned in [cite: 4]
FEATURES = [
    'danceability', 'energy', 'loudness', 'speechiness', 
    'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
]

def main():
    # 1. Setup
    print("--- Starting Project 2: Spotify Genre Segmentation ---")
    preprocessor = SpotifyPreprocessor()
    visualizer = SpotifyVisualizer()
    model = SpotifyModel(n_clusters=6) # Adjust clusters based on 'playlist_genre' count if needed

    # 2. Data Loading & Pre-processing 
    # MAKE SURE your file is named 'spotify_data.csv' inside data/raw/
    df = preprocessor.load_data('data/raw/spotify_data.csv')
    
    if df is not None:
        df = preprocessor.clean_data(df)
        X_scaled = preprocessor.scale_features(df, FEATURES)

        # 3. Correlation Matrix 
        print("Generating Correlation Matrix...")
        visualizer.plot_correlation_matrix(df, FEATURES)

        # 4. Model Building [cite: 11]
        print("Building Clustering Model...")
        df_labeled = model.train_predict(X_scaled, df)

        # 5. Visualizing Clusters 
        # "Plot different clusters according to different parameters like playlist genres"
        
        # Plot A: Mathematical Clusters (What the AI found)
        visualizer.plot_clusters(df_labeled, 'energy', 'acousticness', 'cluster_label', 'ai_clusters')
        
        # Plot B: Actual Genres (The ground truth)
        if 'playlist_genre' in df.columns:
            visualizer.plot_clusters(df_labeled, 'energy', 'acousticness', 'playlist_genre', 'actual_genres')
        
        # Plot C: Clusters vs Playlist Names (as requested explicitly in )
        # Note: We limit this to top 10 playlists to avoid a messy chart
        if 'playlist_name' in df.columns:
            top_playlists = df['playlist_name'].value_counts().head(10).index
            df_top = df_labeled[df_labeled['playlist_name'].isin(top_playlists)]
            visualizer.plot_clusters(df_top, 'danceability', 'valence', 'playlist_name', 'playlist_names')

        # 6. Save Final Result [cite: 11]
        df_labeled.to_csv('data/processed/spotify_clustered_results.csv', index=False)
        print("Analysis complete. Results saved to 'data/processed/spotify_clustered_results.csv'")

if __name__ == "__main__":
    main()