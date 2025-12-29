import matplotlib.pyplot as plt
import seaborn as sns
import os

class SpotifyVisualizer:
    def __init__(self, output_dir='images'):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_correlation_matrix(self, df, feature_cols):
        """
        Show your correlation matrix of features according to the datasets.
        """
        plt.figure(figsize=(12, 10))
        corr = df[feature_cols].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm')
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/correlation_matrix.png")
        plt.close()
        print(f"Correlation Matrix saved to {self.output_dir}/correlation_matrix.png")

    def plot_clusters(self, df, x_col, y_col, hue_col, filename_suffix):
        """
        Find out and plot different clusters according to parameters like 
        playlist genres, playlist names.
        """
        plt.figure(figsize=(10, 6))
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, palette='viridis', alpha=0.6)
        plt.title(f'Cluster Segmentation: {x_col} vs {y_col} (Grouped by {hue_col})')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/cluster_{filename_suffix}.png")
        plt.close()
        print(f"Cluster plot saved: cluster_{filename_suffix}.png")