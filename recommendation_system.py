import pandas as pd
import ast

print("Reading movies dataset...")

movies = pd.read_csv("tmdb_5000_movies.csv")

print("Reading credits dataset...")

credits = pd.read_csv("tmdb_5000_credits.csv")

print()

print("Movies Shape")
print(movies.shape)

print()

print("Credits Shape")
print(credits.shape)

print()

print("Merging both datasets...")

movies = movies.merge(credits, left_on="id", right_on="movie_id")
print("Columns after merge:")
print(movies.columns)
print("Merged Successfully")

print()

print("Shape after merging")
print(movies.shape)

print()

print("Selecting required columns...")

movies = movies[
    [
        "movie_id",
        "title_x",
        "overview",
        "genres",
        "keywords",
        "cast",
        "crew"
    ]
]

print()

print("Checking Missing Values")

print(movies.isnull().sum())

print()

print("Removing rows having missing overview")

movies = movies.dropna()

print()

print("Remaining Rows")

print(movies.shape)

print()


# Extract Genre Names


print("Extracting Genres...")

def get_genres(text):

    data = ast.literal_eval(text)

    names = []

    for item in data:

        names.append(item["name"])

    return names

movies["genres"] = movies["genres"].apply(get_genres)

print("Done")

print()


# Extract Keywords


print("Extracting Keywords...")

def get_keywords(text):

    data = ast.literal_eval(text)

    names = []

    for item in data:

        names.append(item["name"])

    return names

movies["keywords"] = movies["keywords"].apply(get_keywords)

print("Done")

print()


# Extract Top 3 Cast Members


print("Extracting Cast...")

def get_cast(text):

    data = ast.literal_eval(text)

    names = []

    count = 0

    for item in data:

        names.append(item["name"])

        count = count + 1

        if count == 3:

            break

    return names

movies["cast"] = movies["cast"].apply(get_cast)

print("Done")

print()


# Extract Director


print("Extracting Director...")

def get_director(text):

    data = ast.literal_eval(text)

    director = []

    for item in data:

        if item["job"] == "Director":

            director.append(item["name"])

    return director

movies["crew"] = movies["crew"].apply(get_director)

print("Done")

print()

print("First Movie")

print(movies.iloc[0])

print()

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("Creating Tags Column...")

# Convert overview into list of words

movies["overview"] = movies["overview"].apply(lambda x: x.split())

print("Overview converted into words.")

print()

# Combine everything

tags = []

for i in range(len(movies)):

    temp = []

    temp.extend(movies.iloc[i]["overview"])

    temp.extend(movies.iloc[i]["genres"])

    temp.extend(movies.iloc[i]["keywords"])

    temp.extend(movies.iloc[i]["cast"])

    temp.extend(movies.iloc[i]["crew"])

    tags.append(temp)

movies["tags"] = tags

print("Tags Created Successfully")

print()

print("First Movie Tags")

print(movies["tags"].iloc[0])

print()


# Cleaning Tags

print("Cleaning Text...")

clean_tags = []

for tag in movies["tags"]:

    sentence = " ".join(tag)

    sentence = sentence.lower()

    sentence = re.sub(r"[^a-zA-Z ]", " ", sentence)

    sentence = re.sub(r"\s+", " ", sentence)

    clean_tags.append(sentence)

movies["tags"] = clean_tags

print("Cleaning Completed")

print()

print("Sample Tags")

print(movies["tags"].iloc[0])

print()


# TF-IDF


print("Creating TF-IDF Matrix...")

tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2)
)
# Using both unigrams and bigrams helps capture
# phrases like "science fiction" or "dark knight"
# instead of treating every word separately.

tfidf_matrix = tfidf.fit_transform(movies["tags"])

print("TF-IDF Matrix Created")

print()

print("Shape")

print(tfidf_matrix.shape)

print()


# Cosine Similarity


print("Calculating Cosine Similarity...")
# Cosine similarity measures how similar two movie vectors are
# by comparing the angle between them instead of their length.
# This works well for TF-IDF because movie descriptions can have
# different lengths but still describe similar content.
similarity = cosine_similarity(tfidf_matrix)

print("Similarity Matrix Ready")

print()

print("Shape")

print(similarity.shape)

print()


# Recommendation Function


def recommend(movie_name):

    movie_name = movie_name.lower()

    found = False

    movie_index = -1

    for i in range(len(movies)):

        if movies.iloc[i]["title_x"].lower() == movie_name:

            movie_index = i

            found = True

            break

    if found == False:

        print("Movie not found.")

        return []

    distances = similarity[movie_index]

    movie_list = list(enumerate(distances))

    movie_list = sorted(

        movie_list,

        key=lambda x: x[1],

        reverse=True

    )

    recommendations = []

    print()

    print("Recommended Movies")

    print("-")

    count = 0

    for movie in movie_list:

        if movie[0] != movie_index:

            title = movies.iloc[movie[0]]["title_x"]

            recommendations.append(title)

            print(title)

            count = count + 1

        if count == 5:

            break

    return recommendations

print()

print("Backend Ready")

print()

print("Testing Recommendation Function")

recommend("Avatar")