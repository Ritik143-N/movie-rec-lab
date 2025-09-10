-- MovieLens Database Setup and Optimization Queries
-- Project: Movie Recommendation & Analytics Platform
-- Purpose: Demonstrate advanced SQL techniques and performance optimization

-- =============================================
-- 1. DATABASE SETUP
-- =============================================

-- Create database (run as superuser)
CREATE DATABASE movielens;

-- =============================================
-- 2. TABLE PARTITIONING SETUP
-- =============================================

-- Drop existing tables if they exist
DROP TABLE IF EXISTS ratings CASCADE;
DROP TABLE IF EXISTS movies CASCADE;

-- Create partitioned ratings table
CREATE TABLE ratings (
    user_id INTEGER NOT NULL,
    movie_id INTEGER NOT NULL,
    rating FLOAT NOT NULL CHECK (rating >= 1 AND rating <= 5),
    timestamp INTEGER NOT NULL,
    year INTEGER NOT NULL
) PARTITION BY RANGE (year);

-- Create partitions for each year (1995-1998)
CREATE TABLE ratings_1995 PARTITION OF ratings
    FOR VALUES FROM (1995) TO (1996);
CREATE TABLE ratings_1996 PARTITION OF ratings
    FOR VALUES FROM (1996) TO (1997);
CREATE TABLE ratings_1997 PARTITION OF ratings
    FOR VALUES FROM (1997) TO (1998);
CREATE TABLE ratings_1998 PARTITION OF ratings
    FOR VALUES FROM (1998) TO (1999);

-- Create movies table
CREATE TABLE movies (
    movie_id INTEGER PRIMARY KEY,
    title VARCHAR(255) NOT NULL,
    release_date DATE,
    video_release_date DATE,
    imdb_url VARCHAR(255),
    unknown INTEGER DEFAULT 0,
    action INTEGER DEFAULT 0,
    adventure INTEGER DEFAULT 0,
    animation INTEGER DEFAULT 0,
    children INTEGER DEFAULT 0,
    comedy INTEGER DEFAULT 0,
    crime INTEGER DEFAULT 0,
    documentary INTEGER DEFAULT 0,
    drama INTEGER DEFAULT 0,
    fantasy INTEGER DEFAULT 0,
    film_noir INTEGER DEFAULT 0,
    horror INTEGER DEFAULT 0,
    musical INTEGER DEFAULT 0,
    mystery INTEGER DEFAULT 0,
    romance INTEGER DEFAULT 0,
    sci_fi INTEGER DEFAULT 0,
    thriller INTEGER DEFAULT 0,
    war INTEGER DEFAULT 0,
    western INTEGER DEFAULT 0
);

-- =============================================
-- 3. PERFORMANCE OPTIMIZATION INDEXES
-- =============================================

-- Composite index for rating queries
CREATE INDEX idx_movie_rating ON ratings(movie_id, rating);

-- Index for time-based queries
CREATE INDEX idx_ratings_timestamp ON ratings(timestamp);

-- Index for user-based queries  
CREATE INDEX idx_user_rating ON ratings(user_id, rating);

-- Index for movie searches
CREATE INDEX idx_movies_title ON movies USING gin(to_tsvector('english', title));

-- =============================================
-- 4. ADVANCED ANALYTICAL QUERIES
-- =============================================

-- Query 1: Moving Averages with Window Functions
WITH daily_ratings AS (
    SELECT 
        DATE(to_timestamp(timestamp)) as rating_date,
        AVG(rating) as daily_avg,
        COUNT(*) as daily_count,
        STDDEV(rating) as daily_std
    FROM ratings
    GROUP BY DATE(to_timestamp(timestamp))
    HAVING COUNT(*) >= 5
)
SELECT 
    rating_date,
    daily_avg,
    daily_count,
    daily_std,
    -- 7-day moving average
    AVG(daily_avg) OVER (
        ORDER BY rating_date 
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) as moving_avg_7day,
    -- 30-day moving average
    AVG(daily_avg) OVER (
        ORDER BY rating_date 
        ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
    ) as moving_avg_30day,
    -- Trend detection
    daily_avg - LAG(daily_avg) OVER (ORDER BY rating_date) as daily_trend
FROM daily_ratings
ORDER BY rating_date;

-- Query 2: Top Movies Analysis with Bayesian Averaging
WITH movie_stats AS (
    SELECT 
        r.movie_id,
        m.title,
        COUNT(*) as rating_count,
        AVG(r.rating) as avg_rating,
        STDDEV(r.rating) as rating_std,
        -- Bayesian average (prior: mean=3.0, count=10)
        (10 * 3.0 + COUNT(*) * AVG(r.rating)) / (10 + COUNT(*)) as bayesian_avg
    FROM ratings r
    JOIN movies m ON r.movie_id = m.movie_id
    GROUP BY r.movie_id, m.title
    HAVING COUNT(*) >= 20  -- Movies with substantial reviews
)
SELECT 
    title,
    rating_count,
    ROUND(avg_rating::numeric, 3) as avg_rating,
    ROUND(bayesian_avg::numeric, 3) as bayesian_avg,
    ROUND(rating_std::numeric, 3) as rating_std,
    -- Popularity score (combines rating and count)
    ROUND((bayesian_avg * LOG(rating_count + 1))::numeric, 3) as popularity_score
FROM movie_stats
ORDER BY popularity_score DESC
LIMIT 20;

-- Query 3: User Behavior Analysis
WITH user_behavior AS (
    SELECT 
        user_id,
        COUNT(*) as total_ratings,
        AVG(rating) as avg_rating,
        STDDEV(rating) as rating_std,
        MIN(rating) as min_rating,
        MAX(rating) as max_rating,
        -- Rating distribution
        COUNT(CASE WHEN rating = 1 THEN 1 END) as ratings_1,
        COUNT(CASE WHEN rating = 2 THEN 1 END) as ratings_2,
        COUNT(CASE WHEN rating = 3 THEN 1 END) as ratings_3,
        COUNT(CASE WHEN rating = 4 THEN 1 END) as ratings_4,
        COUNT(CASE WHEN rating = 5 THEN 1 END) as ratings_5,
        -- Time span of activity
        (MAX(timestamp) - MIN(timestamp)) / 86400 as active_days
    FROM ratings
    GROUP BY user_id
)
SELECT 
    user_id,
    total_ratings,
    ROUND(avg_rating::numeric, 2) as avg_rating,
    ROUND(rating_std::numeric, 2) as rating_std,
    active_days,
    -- User type classification
    CASE 
        WHEN avg_rating >= 4.0 THEN 'Enthusiast'
        WHEN avg_rating >= 3.5 THEN 'Positive'
        WHEN avg_rating >= 3.0 THEN 'Balanced'
        ELSE 'Critical'
    END as user_type,
    -- Activity level
    CASE 
        WHEN total_ratings >= 200 THEN 'High'
        WHEN total_ratings >= 100 THEN 'Medium'
        ELSE 'Low'
    END as activity_level
FROM user_behavior
ORDER BY total_ratings DESC;

-- Query 4: Genre Analysis and Preferences
SELECT 
    'Action' as genre,
    COUNT(*) as total_movies,
    AVG(subq.avg_rating) as genre_avg_rating,
    COUNT(CASE WHEN subq.rating_count >= 20 THEN 1 END) as popular_movies
FROM movies m
JOIN (
    SELECT movie_id, AVG(rating) as avg_rating, COUNT(*) as rating_count
    FROM ratings GROUP BY movie_id
) subq ON m.movie_id = subq.movie_id
WHERE m.action = 1

UNION ALL

SELECT 'Comedy', COUNT(*), AVG(subq.avg_rating), 
       COUNT(CASE WHEN subq.rating_count >= 20 THEN 1 END)
FROM movies m
JOIN (SELECT movie_id, AVG(rating) as avg_rating, COUNT(*) as rating_count
      FROM ratings GROUP BY movie_id) subq ON m.movie_id = subq.movie_id
WHERE m.comedy = 1

UNION ALL

SELECT 'Drama', COUNT(*), AVG(subq.avg_rating),
       COUNT(CASE WHEN subq.rating_count >= 20 THEN 1 END)
FROM movies m  
JOIN (SELECT movie_id, AVG(rating) as avg_rating, COUNT(*) as rating_count
      FROM ratings GROUP BY movie_id) subq ON m.movie_id = subq.movie_id
WHERE m.drama = 1

ORDER BY genre_avg_rating DESC;

-- Query 5: Performance Testing Queries
-- Test query for index performance comparison
EXPLAIN ANALYZE
SELECT 
    movie_id,
    COUNT(*) as rating_count,
    AVG(rating) as avg_rating,
    STDDEV(rating) as rating_std
FROM ratings
WHERE rating >= 4.0
GROUP BY movie_id
HAVING COUNT(*) > 50
ORDER BY avg_rating DESC, rating_count DESC
LIMIT 10;

-- Test query for partition pruning
EXPLAIN ANALYZE
SELECT 
    COUNT(*) as ratings_1997,
    AVG(rating) as avg_rating_1997,
    MIN(rating) as min_rating,
    MAX(rating) as max_rating
FROM ratings
WHERE year = 1997;

-- =============================================
-- 6. DATA QUALITY AND MAINTENANCE
-- =============================================

-- Check for data quality issues
SELECT 
    'Total Ratings' as metric,
    COUNT(*) as value
FROM ratings

UNION ALL

SELECT 'Unique Users', COUNT(DISTINCT user_id) FROM ratings

UNION ALL  

SELECT 'Unique Movies', COUNT(DISTINCT movie_id) FROM ratings

UNION ALL

SELECT 'Rating Range Check', 
       COUNT(CASE WHEN rating < 1 OR rating > 5 THEN 1 END)
FROM ratings

UNION ALL

SELECT 'Orphaned Ratings', 
       COUNT(CASE WHEN m.movie_id IS NULL THEN 1 END)
FROM ratings r
LEFT JOIN movies m ON r.movie_id = m.movie_id;

-- Table size and performance statistics
SELECT 
    schemaname,
    tablename,
    attname,
    n_distinct,
    correlation
FROM pg_stats 
WHERE tablename IN ('ratings', 'movies')
ORDER BY tablename, attname;

-- =============================================
-- 7. BACKUP AND MAINTENANCE SCRIPTS
-- =============================================

-- Create backup of specific partition
-- pg_dump -t ratings_1997 movielens > ratings_1997_backup.sql

-- Analyze tables for query optimization
ANALYZE ratings;
ANALYZE movies;

-- Vacuum for maintenance
VACUUM ANALYZE ratings;
VACUUM ANALYZE movies;
