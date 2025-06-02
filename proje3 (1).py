# === Imports ===
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import random

from surprise import SVD, Dataset, Reader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

warnings.filterwarnings('ignore')

# === Load Data ===
ratings_path = "ratings.csv"
movies_path = "movies.csv"
tags_path   = "tags.csv"

ratings_df = pd.read_csv(ratings_path)
movies_df  = pd.read_csv(movies_path)
tags_df    = pd.read_csv(tags_path)

# === Fill Missing Values ===
tags_df['tag'] = tags_df['tag'].fillna('')
movies_df['genres'] = movies_df['genres'].fillna('')

# === Combine Tags Per Movie ===
tags_merged = tags_df.groupby('movieId')['tag'].apply(lambda x: " ".join(x)).reset_index()
movies_merged = pd.merge(movies_df, tags_merged, on='movieId', how='left')
movies_merged['tag'] = movies_merged['tag'].fillna('')
movies_merged['content'] = movies_merged['genres'] + " " + movies_merged['tag']

# === Sampling for Memory Efficiency ===
sample_size = 20000
if len(movies_merged) > sample_size:
    movies_merged = movies_merged.sample(n=sample_size, random_state=42).reset_index(drop=True)

# === TF-IDF + TruncatedSVD ===
tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
tfidf_matrix = tfidf.fit_transform(movies_merged['content'])

svd = TruncatedSVD(n_components=300, random_state=42)
tfidf_reduced = svd.fit_transform(tfidf_matrix)

cosine_sim = cosine_similarity(tfidf_reduced, tfidf_reduced)

# === Mapping for Movie IDs ===
movieId_to_index = pd.Series(data=movies_merged.index, index=movies_merged['movieId'])

# === Content-Based Recommender ===
def content_based_recommender(movie_id, top_n=10):
    if movie_id not in movieId_to_index:
        return []
    idx = movieId_to_index[movie_id]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    return movies_merged['movieId'].iloc[movie_indices].tolist()

# === Collaborative Filtering (SVD) ===
reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(ratings_df[['userId', 'movieId', 'rating']], reader)
trainset = data.build_full_trainset()

algo = SVD(n_factors=100, random_state=42)
algo.fit(trainset)

def collaborative_filtering_recommender(user_id, top_n=10):
    user_rated = ratings_df[ratings_df['userId'] == user_id]['movieId'].unique()
    all_movie_ids = movies_merged['movieId'].unique()
    predictions = [
        (m_id, algo.predict(uid=user_id, iid=m_id).est)
        for m_id in all_movie_ids if m_id not in user_rated
    ]
    predictions.sort(key=lambda x: x[1], reverse=True)
    return [m[0] for m in predictions[:top_n]]

# === Hybrid Recommender ===
def hybrid_recommender(user_id, movie_id=None, top_n=10, alpha=0.5):
    user_rated = ratings_df[ratings_df['userId'] == user_id]['movieId'].unique()
    all_movie_ids = movies_merged['movieId'].unique()

    cf_predictions = {
        m_id: algo.predict(uid=user_id, iid=m_id).est
        for m_id in all_movie_ids if m_id not in user_rated
    }

    content_scores = {}
    if movie_id in movieId_to_index:
        idx = movieId_to_index[movie_id]
        sim_scores = cosine_sim[idx]
        for i, score in enumerate(sim_scores):
            mid = movies_merged.loc[i, 'movieId']
            content_scores[mid] = score
    else:
        content_scores = {m_id: 0.0 for m_id in all_movie_ids}

    hybrid_scores = {
        m_id: alpha * content_scores.get(m_id, 0.0) + (1 - alpha) * cf_predictions[m_id]
        for m_id in cf_predictions
    }

    sorted_movies = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
    return [m[0] for m in sorted_movies[:top_n]]

# === Example Test ===
example_user = ratings_df['userId'].sample(1, random_state=123).iloc[0]
example_movie = movies_merged['movieId'].sample(1, random_state=456).iloc[0]
title = movies_merged[movies_merged['movieId'] == example_movie]['title'].values[0]

print(f"\nHybrid recommendations for user={example_user} referencing '{title}':")
hybrid_recs = hybrid_recommender(example_user, example_movie, top_n=5)

for i, m_id in enumerate(hybrid_recs, 1):
    rec_title = movies_merged[movies_merged['movieId'] == m_id]['title'].values[0]
    pred_rating = algo.predict(uid=example_user, iid=m_id).est
    print(f"  {i}. {rec_title} (ID: {m_id}) | Predicted Rating: {pred_rating:.2f}")
