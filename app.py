import streamlit as st
import pandas as pd
import ast

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_data
def load_data():
    """
    Load and merge movie datasets.
    """

    try:

        movies = pd.read_csv("tmdb_5000_movies.csv")

        credits = pd.read_csv("tmdb_5000_credits.csv")

        data = movies.merge(

            credits,

            left_on="id",

            right_on="movie_id"

        )

        return data

    except FileNotFoundError:

        return None


def convert_names(text):

    names = []

    try:

        items = ast.literal_eval(text)

        for item in items:

            names.append(item["name"])

    except:

        return []

    return names


@st.cache_data
def prepare_data(data):

    data = data.copy()

    data["overview"] = data["overview"].fillna("")

    data["genres"] = data["genres"].apply(convert_names)

    data["keywords"] = data["keywords"].apply(convert_names)

    data["cast"] = data["cast"].apply(convert_names)

    data["combined_text"] = (

        data["overview"]

        + " "

        + data["genres"].apply(lambda x: " ".join(x))

        + " "

        + data["keywords"].apply(lambda x: " ".join(x))

        + " "

        + data["cast"].apply(lambda x: " ".join(x[:3]))

    )

    return data


@st.cache_resource
def create_similarity(data):
    """
    TF-IDF converts movie text into vectors.

    ngram_range=(1,2) considers both
    single words and two-word phrases.

    Cosine similarity compares these vectors.
    Higher score means more similar movies.
    """

    vectorizer = TfidfVectorizer(

        stop_words="english",

        ngram_range=(1, 2)

    )

    matrix = vectorizer.fit_transform(

        data["combined_text"]

    )

    similarity = cosine_similarity(

        matrix,

        matrix

    )

    return similarity


def recommend(movie_name, data, similarity):

    if movie_name not in data["title_x"].values:

        return None

    index = data[data["title_x"] == movie_name].index[0]

    scores = list(

        enumerate(similarity[index])

    )

    scores = sorted(

        scores,

        key=lambda x: x[1],

        reverse=True

    )[1:6]

    recommendations = []

    for item in scores:

        movie = data.iloc[item[0]]["title_x"]

        score = round(item[1], 3)

        recommendations.append(

            {

                "Movie": movie,

                "Similarity Score": score

            }

        )

    return pd.DataFrame(recommendations)


st.title("Movie Recommendation System")

st.write(
    "This application recommends similar movies using TF-IDF and cosine similarity."
)

dataset = load_data()

if dataset is None:

    st.error("Dataset files are missing.")

    st.stop()

dataset = prepare_data(dataset)

similarity = create_similarity(dataset)

movie = st.selectbox(

    "Choose a Movie",

    sorted(dataset["title_x"].unique())

)

if st.button("Recommend Movies"):

    result = recommend(

        movie,

        dataset,

        similarity

    )

    if result is None:

        st.warning("Movie not found.")

    else:

        st.subheader("Recommended Movies")

        st.dataframe(result)