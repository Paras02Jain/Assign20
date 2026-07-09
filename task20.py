import pandas as pd
import ast

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def load_dataset():

    """
    Load movie and credit datasets.
    """

    try:

        movies = pd.read_csv("tmdb_5000_movies.csv")

        credits = pd.read_csv("tmdb_5000_credits.csv")

        return movies, credits

    except FileNotFoundError:

        print("Dataset files not found.")

        return None, None


def merge_dataset(movies, credits):

    merged = movies.merge(

        credits,

        left_on="id",

        right_on="movie_id"

    )

    return merged


def convert_names(text):

    names = []

    try:

        data = ast.literal_eval(text)

        for item in data:

            names.append(

                item["name"]

            )

    except:

        return []

    return names


def preprocess_data(df):

    df = df.copy()

    df["overview"] = df["overview"].fillna("")

    df["genres"] = df["genres"].apply(convert_names)

    df["keywords"] = df["keywords"].apply(convert_names)

    df["cast"] = df["cast"].apply(convert_names)

    df["combined_text"] = (

        df["overview"]

        + " "

        + df["genres"].apply(

            lambda x: " ".join(x)

        )

        + " "

        + df["keywords"].apply(

            lambda x: " ".join(x)

        )

        + " "

        + df["cast"].apply(

            lambda x: " ".join(x[:3])

        )

    )

    return df


def create_tfidf_matrix(df):

    """
    ngram_range=(1,2)

    Uses both single words and two-word phrases.
    This usually improves recommendation quality.
    """

    vectorizer = TfidfVectorizer(

        stop_words="english",

        ngram_range=(1, 2)

    )

    matrix = vectorizer.fit_transform(

        df["combined_text"]

    )

    return matrix, vectorizer


def calculate_similarity(matrix):

    """
    Cosine similarity compares document vectors.

    A score close to 1 means very similar.

    A score close to 0 means very different.
    """

    similarity = cosine_similarity(

        matrix,

        matrix

    )

    return similarity


def recommend_movies(movie_name, df, similarity, top_n=5):
    """
    Recommend similar movies using cosine similarity.

    Cosine similarity measures the angle between TF-IDF vectors.
    A higher score means the movies have more similar content.
    """

    movie_name = movie_name.strip()

    if movie_name not in df["title_x"].values:

        return None

    movie_index = df[df["title_x"] == movie_name].index[0]

    similarity_scores = list(enumerate(similarity[movie_index]))

    similarity_scores = sorted(

        similarity_scores,

        key=lambda x: x[1],

        reverse=True

    )

    recommendations = []

    for item in similarity_scores[1:top_n + 1]:

        movie = df.iloc[item[0]]["title_x"]

        score = round(item[1], 3)

        recommendations.append(

            (movie, score)

        )

    return recommendations


def task2(df, similarity):

    print("\nTask 2")

    test_movies = [

        "Avatar",

        "Batman Begins",

        "Iron Man",

        "The Dark Knight"

    ]

    for movie in test_movies:

        print("\nMovie :", movie)

        results = recommend_movies(

            movie,

            df,

            similarity

        )

        if results is None:

            print("Movie not found.")

            continue

        for name, score in results:

            print(name, "-", score)


def task3(df, similarity):

    print("\nTask 3")

    while True:

        movie = input("\nEnter Movie Name (type exit to stop): ")

        if movie.lower() == "exit":

            break

        recommendations = recommend_movies(

            movie,

            df,

            similarity

        )

        if recommendations is None:

            print("Movie not available in dataset.")

            continue

        print("\nRecommended Movies")

        for movie_name, score in recommendations:

            print(movie_name)

            print("Similarity Score :", score)

            print()


def main():

    movies, credits = load_dataset()

    if movies is None or credits is None:

        return

    data = merge_dataset(

        movies,

        credits

    )

    data = preprocess_data(

        data

    )

    tfidf_matrix, vectorizer = create_tfidf_matrix(

        data

    )

    similarity = calculate_similarity(

        tfidf_matrix

    )

    task2(

        data,

        similarity

    )

    task3(

        data,

        similarity

    )


if __name__ == "__main__":

    main()


