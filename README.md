# Movie Recommendation & Analytics Platform

This project implements a comprehensive movie recommendation and analytics system using the MovieLens dataset. The system combines data engineering, analytics, and machine learning to provide insights and recommendations.

## Project Structure

```
movie-rec-lab/
├── data/               # Dataset storage
├── notebooks/         # Jupyter notebooks
├── src/              # Source code
├── sql/              # SQL queries and database scripts
└── docs/             # Documentation
```

## Features

1. **Data Processing & Optimization**
   - Efficient data loading using Polars
   - Memory optimization techniques
   - Performance benchmarking

2. **Database Operations**
   - PostgreSQL integration
   - Table partitioning
   - Advanced SQL queries
   - Performance optimization with indexes

3. **Exploratory Data Analysis**
   - Automated profile reports
   - Interactive visualizations
   - Statistical analysis

4. **Mathematical Models**
   - SVD for collaborative filtering
   - Bayesian rating prediction
   - Optimal Transport analysis

5. **Machine Learning**
   - Rating prediction (supervised learning)
   - User clustering (unsupervised learning)
   - Dimensionality reduction with PCA

## Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/movie-rec-lab.git
   cd movie-rec-lab
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up PostgreSQL database:
   - Create a database named 'movielens'
   - Update database credentials in the notebook

5. Run the Jupyter notebooks:
   ```bash
   jupyter notebook
   ```

## Usage

1. Start with the main notebook: `notebooks/01_movie_recommendation_system.ipynb`
2. Follow the step-by-step analysis and implementation
3. Modify parameters and models as needed

## Contributing

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- MovieLens dataset from GroupLens Research
- Contributors and maintainers of the used libraries
