"""
Movie Recommendation Engine - Production Implementation
=====================================================

This module implements the core recommendation system using SVD-based collaborative filtering
with additional Bayesian rating adjustments and performance optimizations.

Author: Your Name
Project: Movie Recommendation & Analytics Platform
Version: 1.0
"""

import numpy as np
import pandas as pd
import polars as pl
from sklearn.decomposition import TruncatedSVD
from scipy import stats
from typing import List, Tuple, Dict, Optional
import logging
import time
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MovieRecommendationEngine:
    """
    Advanced Movie Recommendation Engine using SVD-based Collaborative Filtering
    
    Features:
    - SVD matrix factorization for collaborative filtering
    - Bayesian rating adjustments for cold-start problems
    - Performance-optimized data loading with Polars
    - Comprehensive error handling and logging
    - Scalable architecture for production deployment
    """
    
    def __init__(self, n_components: int = 50, random_state: int = 42):
        """
        Initialize the recommendation engine
        
        Args:
            n_components: Number of latent factors for SVD decomposition
            random_state: Random seed for reproducible results
        """
        self.n_components = n_components
        self.random_state = random_state
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=random_state)
        
        # Model state
        self.is_trained = False
        self.rating_matrix = None
        self.user_factors = None
        self.movie_factors = None
        self.global_mean = None
        
        # Data storage
        self.ratings_df = None
        self.movies_df = None
        self.user_movie_matrix = None
        
        logger.info(f"Initialized RecommendationEngine with {n_components} components")
    
    def load_data(self, data_path: str) -> None:
        """
        Load MovieLens dataset using optimized Polars processing
        
        Args:
            data_path: Path to the MovieLens dataset directory
        """
        start_time = time.time()
        logger.info("Loading MovieLens dataset...")
        
        try:
            # Load ratings with Polars for optimal performance
            ratings_path = Path(data_path) / "u.data"
            movies_path = Path(data_path) / "u.item"
            
            # Load ratings data
            self.ratings_pl = pl.read_csv(
                ratings_path,
                separator='\t',
                has_header=False,
                new_columns=['user_id', 'movie_id', 'rating', 'timestamp']
            )
            
            # Load movie data  
            self.movies_pl = pl.read_csv(
                movies_path,
                separator='|',
                has_header=False,
                encoding='latin1',
                new_columns=['movie_id', 'title', 'release_date', 'video_release_date',
                           'IMDb_URL', 'unknown', 'Action', 'Adventure', 'Animation',
                           'Children', 'Comedy', 'Crime', 'Documentary', 'Drama',
                           'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
                           'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western']
            )
            
            # Convert to pandas for sklearn compatibility
            self.ratings_df = self.ratings_pl.to_pandas()
            self.movies_df = self.movies_pl.to_pandas()
            
            # Calculate global statistics
            self.global_mean = self.ratings_df['rating'].mean()
            
            load_time = time.time() - start_time
            logger.info(f"Data loaded successfully in {load_time:.2f} seconds")
            logger.info(f"Dataset size: {len(self.ratings_df):,} ratings, {len(self.movies_df):,} movies")
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def prepare_matrix(self) -> None:
        """
        Create and prepare the user-movie rating matrix for SVD decomposition
        """
        logger.info("Preparing user-movie rating matrix...")
        
        try:
            # Create pivot table (user-movie matrix)
            self.rating_matrix = self.ratings_df.pivot(
                index='user_id',
                columns='movie_id', 
                values='rating'
            ).fillna(0)
            
            # Calculate sparsity
            total_cells = self.rating_matrix.shape[0] * self.rating_matrix.shape[1]
            empty_cells = (self.rating_matrix == 0).sum().sum()
            sparsity = (empty_cells / total_cells) * 100
            
            logger.info(f"Matrix shape: {self.rating_matrix.shape}")
            logger.info(f"Sparsity: {sparsity:.1f}% (typical for recommendation systems)")
            
        except Exception as e:
            logger.error(f"Error preparing matrix: {e}")
            raise
    
    def train_model(self) -> None:
        """
        Train the SVD-based collaborative filtering model
        """
        if self.rating_matrix is None:
            raise ValueError("Rating matrix not prepared. Call prepare_matrix() first.")
        
        logger.info("Training SVD-based recommendation model...")
        start_time = time.time()
        
        try:
            # Fit SVD model
            self.user_factors = self.svd_model.fit_transform(self.rating_matrix)
            self.movie_factors = self.svd_model.components_
            
            # Calculate explained variance
            explained_variance = self.svd_model.explained_variance_ratio_.sum()
            
            train_time = time.time() - start_time
            self.is_trained = True
            
            logger.info(f"Model trained successfully in {train_time:.2f} seconds")
            logger.info(f"Explained variance: {explained_variance:.1%}")
            logger.info(f"Matrix compression: {self.rating_matrix.size / self.user_factors.size:.1f}x")
            
        except Exception as e:
            logger.error(f"Error training model: {e}")
            raise
    
    def bayesian_average(self, ratings: np.ndarray, prior_mean: float = 3.0, 
                        prior_count: int = 10) -> float:
        """
        Calculate Bayesian average to handle movies with few ratings
        
        Args:
            ratings: Array of ratings for a movie
            prior_mean: Prior belief about average rating
            prior_count: Confidence in prior belief
            
        Returns:
            Bayesian adjusted average rating
        """
        if len(ratings) == 0:
            return prior_mean
        
        count = len(ratings)
        mean = np.mean(ratings)
        
        return (prior_count * prior_mean + count * mean) / (prior_count + count)
    
    def get_user_recommendations(self, user_id: int, n_recommendations: int = 10,
                               exclude_rated: bool = True) -> List[Tuple[int, str, float]]:
        """
        Generate personalized movie recommendations for a user
        
        Args:
            user_id: Target user ID
            n_recommendations: Number of recommendations to return
            exclude_rated: Whether to exclude already-rated movies
            
        Returns:
            List of tuples (movie_id, title, predicted_rating)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model() first.")
        
        if user_id not in self.rating_matrix.index:
            logger.warning(f"User {user_id} not found in dataset")
            return self._get_popular_movies(n_recommendations)
        
        try:
            # Get user's latent factor representation
            user_idx = self.rating_matrix.index.get_loc(user_id)
            user_vector = self.user_factors[user_idx]
            
            # Calculate predicted ratings for all movies
            predicted_ratings = np.dot(user_vector, self.movie_factors)
            
            # Get candidate movies
            if exclude_rated:
                rated_movies = set(self.ratings_df[self.ratings_df['user_id'] == user_id]['movie_id'])
                candidate_movies = [mid for mid in self.rating_matrix.columns if mid not in rated_movies]
            else:
                candidate_movies = list(self.rating_matrix.columns)
            
            # Score and rank movies
            movie_scores = []
            for movie_id in candidate_movies:
                if movie_id in self.rating_matrix.columns:
                    movie_idx = self.rating_matrix.columns.get_loc(movie_id)
                    predicted_score = predicted_ratings[movie_idx]
                    
                    # Apply Bayesian adjustment
                    movie_ratings = self.ratings_df[self.ratings_df['movie_id'] == movie_id]['rating']
                    bayesian_score = self.bayesian_average(movie_ratings.values)
                    
                    # Combine SVD prediction with Bayesian average (weighted)
                    final_score = 0.7 * predicted_score + 0.3 * bayesian_score
                    
                    movie_scores.append((movie_id, final_score))
            
            # Sort and get top recommendations
            movie_scores.sort(key=lambda x: x[1], reverse=True)
            top_recommendations = movie_scores[:n_recommendations]
            
            # Get movie titles
            recommendations = []
            for movie_id, score in top_recommendations:
                movie_title = self.movies_df[self.movies_df['movie_id'] == movie_id]['title'].iloc[0]
                recommendations.append((movie_id, movie_title, score))
            
            logger.info(f"Generated {len(recommendations)} recommendations for user {user_id}")
            return recommendations
            
        except Exception as e:
            logger.error(f"Error generating recommendations for user {user_id}: {e}")
            return self._get_popular_movies(n_recommendations)
    
    def _get_popular_movies(self, n_movies: int) -> List[Tuple[int, str, float]]:
        """
        Fallback method to get popular movies for cold-start users
        
        Args:
            n_movies: Number of popular movies to return
            
        Returns:
            List of popular movies with Bayesian ratings
        """
        movie_stats = self.ratings_df.groupby('movie_id').agg({
            'rating': ['count', 'mean']
        }).reset_index()
        
        movie_stats.columns = ['movie_id', 'count', 'mean']
        
        # Calculate Bayesian averages
        movie_stats['bayesian_avg'] = movie_stats.apply(
            lambda row: self.bayesian_average(
                np.full(int(row['count']), row['mean'])
            ), axis=1
        )
        
        # Sort by popularity (rating count) and quality (Bayesian average)
        movie_stats['popularity_score'] = movie_stats['bayesian_avg'] * np.log(movie_stats['count'] + 1)
        top_movies = movie_stats.nlargest(n_movies, 'popularity_score')
        
        # Get titles
        recommendations = []
        for _, row in top_movies.iterrows():
            movie_id = int(row['movie_id'])
            title = self.movies_df[self.movies_df['movie_id'] == movie_id]['title'].iloc[0]
            score = row['bayesian_avg']
            recommendations.append((movie_id, title, score))
        
        return recommendations
    
    def evaluate_model(self, test_size: float = 0.2) -> Dict[str, float]:
        """
        Evaluate model performance using train/test split
        
        Args:
            test_size: Proportion of data to use for testing
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train_model() first.")
        
        logger.info("Evaluating model performance...")
        
        try:
            # Split ratings for evaluation
            from sklearn.model_selection import train_test_split
            
            train_ratings, test_ratings = train_test_split(
                self.ratings_df, test_size=test_size, random_state=self.random_state
            )
            
            # Calculate predictions for test set
            predictions = []
            actuals = []
            
            for _, row in test_ratings.iterrows():
                user_id = row['user_id']
                movie_id = row['movie_id']
                actual_rating = row['rating']
                
                if (user_id in self.rating_matrix.index and 
                    movie_id in self.rating_matrix.columns):
                    
                    user_idx = self.rating_matrix.index.get_loc(user_id)
                    movie_idx = self.rating_matrix.columns.get_loc(movie_id)
                    
                    user_vector = self.user_factors[user_idx]
                    predicted_rating = np.dot(user_vector, self.movie_factors[:, movie_idx])
                    
                    predictions.append(predicted_rating)
                    actuals.append(actual_rating)
            
            # Calculate metrics
            predictions = np.array(predictions)
            actuals = np.array(actuals)
            
            rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
            mae = np.mean(np.abs(predictions - actuals))
            
            metrics = {
                'rmse': rmse,
                'mae': mae,
                'coverage': len(predictions) / len(test_ratings),
                'n_predictions': len(predictions)
            }
            
            logger.info(f"Evaluation complete: RMSE={rmse:.3f}, MAE={mae:.3f}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating model: {e}")
            raise
    
    def get_model_info(self) -> Dict:
        """
        Get comprehensive information about the trained model
        
        Returns:
            Dictionary containing model statistics and configuration
        """
        if not self.is_trained:
            return {"status": "Model not trained"}
        
        info = {
            "model_type": "SVD Collaborative Filtering",
            "n_components": self.n_components,
            "explained_variance_ratio": self.svd_model.explained_variance_ratio_.sum(),
            "matrix_shape": self.rating_matrix.shape,
            "n_users": len(self.rating_matrix.index),
            "n_movies": len(self.rating_matrix.columns),
            "n_ratings": len(self.ratings_df),
            "global_mean_rating": self.global_mean,
            "sparsity": ((self.rating_matrix == 0).sum().sum() / self.rating_matrix.size) * 100,
            "compression_ratio": self.rating_matrix.size / self.user_factors.size
        }
        
        return info


# Example usage and testing
def main():
    """
    Example usage of the MovieRecommendationEngine
    """
    # Initialize the recommendation engine
    engine = MovieRecommendationEngine(n_components=50)
    
    # Load data (update path as needed)
    data_path = "../data/ml-100k"
    engine.load_data(data_path)
    
    # Prepare matrix and train model
    engine.prepare_matrix()
    engine.train_model()
    
    # Generate recommendations for a sample user
    user_id = 196
    recommendations = engine.get_user_recommendations(user_id, n_recommendations=5)
    
    print(f"\nTop 5 Recommendations for User {user_id}:")
    for i, (movie_id, title, score) in enumerate(recommendations, 1):
        print(f"{i}. {title} (Score: {score:.2f})")
    
    # Evaluate model performance
    metrics = engine.evaluate_model()
    print(f"\nModel Performance:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.3f}")
    
    # Display model information
    model_info = engine.get_model_info()
    print(f"\nModel Information:")
    for key, value in model_info.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
