# Assignment 20 - Movie Recommendation System using TF-IDF

## Project Overview

This project is a content-based movie recommendation system built using the TMDB 5000 Movies Dataset.

The recommendation system uses TF-IDF Vectorization and Cosine Similarity to recommend movies similar to the selected movie.

---

## Technologies Used

- Python
- Pandas
- Streamlit
- Scikit-learn

---

## Dataset

- tmdb_5000_movies.csv
- tmdb_5000_credits.csv

Dataset Link:

https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

## Features

- Content-based Recommendation
- TF-IDF Vectorization
- Cosine Similarity
- Streamlit Interface
- Error Handling
- Movie Search
- Top 5 Recommendations

---

## How to Run

Install packages

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

## Example

Movie Selected

```
Avatar
```

Recommended Movies

```
John Carter

Guardians of the Galaxy

Star Trek

The Fifth Element

Titan A.E.
```

---

## Challenges I Faced

Initially I had difficulty combining the movie and credits datasets because both files had different key columns.

After merging the datasets, I learned how to extract useful information from JSON-like columns such as genres, keywords and cast.

Another challenge was understanding how cosine similarity compares movie vectors. After experimenting with different movies, I understood that higher similarity scores indicate more similar movie content.

---

## What I Learned

This assignment helped me understand how TF-IDF converts text into numerical vectors.

I also learned how cosine similarity measures the similarity between movie descriptions.

Finally, I learned how to build a simple Streamlit application and deploy it online.

---
