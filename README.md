# Movie Recommendation System

A Content-Based Movie Recommendation System that recommends movies based on their content, including genres, keywords, overview, cast, and director.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Joblib

## Project Workflow
1. Data loading and preprocessing
2. Feature extraction from movie metadata
3. Text preprocessing using stemming
4. Feature vectorization using CountVectorizer
5. Similarity calculation using Cosine Similarity
6. Movie recommendations based on similarity scores

## Dataset
This project uses the TMDB 5000 Movie Dataset.

Download: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Place the downloaded CSV files inside the `data/` directory.

## How to Run
1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies using `pip install -r requirements.txt`.
4. Open `notebook/movie_recommendation.ipynb`.
5. Run all cells to generate recommendations and save the artifacts.