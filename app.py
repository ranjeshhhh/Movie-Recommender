
import streamlit as st
import pandas as pd
import pickle
from scipy.sparse import load_npz
import os

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Movies Predictor",
    page_icon="🎬",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #080d1a, #111827);
        color: #ffffff;
    }

    .main-title {
        font-size: 48px;
        font-weight: 800;
        color: #ffffff;
        text-align: center;
        margin-bottom: 5px;
    }

    .sub-title {
        text-align: center;
        color: #9ca3af;
        font-size: 16px;
        margin-bottom: 35px;
    }

    .section-title {
        font-size: 25px;
        font-weight: 700;
        color: #ffffff;
        margin-top: 30px;
        margin-bottom: 18px;
    }

    .movie-title {
        font-size: 16px;
        font-weight: 600;
        color: #ffffff;
        margin-top: 8px;
        text-align: center;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #7c3aed);
        color: white;
        border: none;
        border-radius: 10px;
        height: 48px;
        font-weight: 600;
        width: 100%;
    }

    div.stButton > button:hover {
        border: 1px solid #818cf8;
        color: white;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():

    with open("data/movies.pkl", "rb") as file:
        movies_data = pickle.load(file)

    similarity_data = load_npz("data/similarity.npz")

    movies_data = movies_data.reset_index(drop=True)

    if len(movies_data) != similarity_data.shape[0]:
        raise ValueError("Movies and similarity matrix do not match!")

    return movies_data, similarity_data


try:
    movies, similarity = load_data()

except Exception as e:
    st.error(f"Unable to load movie data: {e}")
    st.stop()
# ---------------- RECOMMENDATION FUNCTION ----------------

def recommend(movie):

    movie_index = movies[movies["title"] == movie].index[0]

    distances = similarity[movie_index].toarray().ravel()

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for i in movie_list:

        movie_data = movies.iloc[i[0]]

        recommended_movies.append({
            "title": movie_data["title"],
            "poster": movie_data.get("poster_path", None),
            "similarity": float(i[1])
        })

    return recommended_movies


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title"> Movies Predictor</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Discover movies you will love, powered by AI.</div>',
    unsafe_allow_html=True
)


# ---------------- SEARCH SECTION ----------------

st.markdown(
    '<div class="section-title">Find Your Next Movie 🍿</div>',
    unsafe_allow_html=True
)

movie_list = movies["title"].dropna().astype(str).tolist()

selected_movie = st.selectbox(
    "Search or select a movie",
    movie_list,
    index=None,
    placeholder="Type a movie name..."
)

if st.button("Recommend Movies"):

    if selected_movie is None:
        st.warning("Please select a movie first.")

    else:

        recommendations = recommend(selected_movie)

        st.markdown(
            '<div class="section-title">Recommended For You</div>',
            unsafe_allow_html=True
        )

        cols = st.columns(5)

        for col, movie in zip(cols, recommendations):

            with col:

                poster_path = movie["poster"]

                if isinstance(poster_path, str) and poster_path.strip():

                    poster_url = (
                        "https://image.tmdb.org/t/p/w500"
                        + poster_path
                    )

                    st.image(poster_url, use_container_width=True)

                else:
                    st.info("Poster unavailable")

                st.markdown(
                    f'<div class="movie-title">{movie["title"]}</div>',
                    unsafe_allow_html=True
                )

                # st.caption(
                #     f"Similarity: {movie['similarity']:.2%}"
                # )


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center style='color:#9ca3af;'>"
    "Movies Predictor |  By Ranjesh | 2026 "
    "</center>",
    unsafe_allow_html=True
)
