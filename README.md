# Spotify Genre Segmentation Project

## 📌 Project Overview
[cite_start]This project involves building an automated system to analyze Spotify tracks and group them into clusters based on their auditory features[cite: 5]. [cite_start]By leveraging Machine Learning techniques (K-Means Clustering), the system segments songs into distinct groups, providing a foundation for a music recommendation engine[cite: 2, 4].

[cite_start]The algorithm analyzes key features such as **Danceability**, **Energy**, **Acousticness**, and **Valence** to understand the "auditory properties" of diverse songs[cite: 4].

## 📂 Directory Structure
The project follows a modular data science architecture:
```text
Spotify_Genre_Segmentation/
│
├── data/
│   ├── raw/                  # Original dataset (spotify_data.csv)
│   └── processed/            # Clustered results (spotify_clustered_results.csv)
│
├── images/                   # Generated plots and correlation matrices
│
├── src/                      # Source code modules
│   ├── preprocessor.py       # Data cleaning and scaling
│   ├── visualization.py      # Plotting logic
│   └── clustering.py         # K-Means model implementation
│
├── main.py                   # Main execution script
└── requirements.txt          # Python dependencies