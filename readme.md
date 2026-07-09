# Movie Recommendation System
 
 
## Project Objective
 
The objective of this project is to recommend movies that are similar to the movie selected by the user.
 
The recommendation is based on movie content such as overview, genres, keywords, cast and director.
 
---
## Live Demo
 
🚀 Streamlit App:
 
 
## GitHub Repository
 
 
 
## Dataset
 
TMDB 5000 Movie Dataset
TMDB 5000 Movie Dataset | Kaggle
 
Files Used
 
- tmdb_5000_movies.csv
- tmdb_5000_credits.csv
 
Total Movies : 4803
 
---
 
## Technologies Used
 
- Python
- Pandas
- Streamlit
- Scikit-Learn
 
---
 
## Features
 
- Select any movie
- Get Top 5 similar movies
- Uses TF-IDF
- Uses Cosine Similarity
 
---
 
## Project Files
 
- app.py
- recommendation_system.py
- tmdb_5000_movies.csv
- tmdb_5000_credits.csv
- requirements.txt
 
---
 
## How to Run
 
Install libraries
 
```bash
pip install -r requirements.txt
```
 
Run Streamlit
 
```bash
streamlit run app.py
```
 
---
 
## What I Learned
 
Working on this project helped me understand how a content-based recommendation system suggests similar movies based on their features instead of user ratings.
 
I learned how TF-IDF represents movie information as numerical vectors and how cosine similarity identifies movies with similar content. I also gained hands-on experience with data preprocessing, feature engineering, and building an interactive web application using Streamlit.
 
---
 
## Challenges
 
The most challenging part was preparing the dataset. Information such as genres, keywords, cast, crew, and overview was spread across different columns and files, so I had to clean, merge, and combine them into a single feature for recommendation.
 
Another challenge was choosing the right text representation. After experimenting with TF-IDF and tuning its parameters, I was able to generate more meaningful movie recommendations.
 
---
 
## Conclusion
 
This assignment gave me practical experience in building an end-to-end recommendation system, starting from raw data preprocessing to model development and deployment. It also helped me understand how machine learning techniques can be applied to solve real-world recommendation problems in a simple and effective way.
TMDB 5000 Movie Dataset | Kaggle
Metadata on ~5,000 movies from TMDb
 