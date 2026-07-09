import streamlit as st

from recommendation_system import recommend
from recommendation_system import movies

st.title("Movie Recommendation System")

st.write("This app recommends movies based on similar content.")

movie_names = movies["title_x"].tolist()

selected_movie = st.selectbox(

    "Select a Movie",

    movie_names

)

if st.button("Recommend"):

    st.write("Recommended Movies")

    recommendations = recommend(selected_movie)

    if len(recommendations) == 0:

        st.write("Movie not found.")

    else:

        count = 1

        for movie in recommendations:

            st.write(str(count) + ". " + movie)

            count = count + 1