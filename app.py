import streamlit as st
import pickle
import string
import emoji
import pandas as pd
import nltk

from nltk.corpus import stopwords


# Download stopwords
nltk.download("stopwords")


# ----------------------------
# Load Model Files
# ----------------------------

svm_model = pickle.load(
    open("svm_model_tfidf.pkl","rb")
)


tfidf_vectorizer = pickle.load(
    open("tfidf_vectorizer.pkl","rb")
)

emotion_mapping = pickle.load(
    open("emotion_mapping.pkl", "rb")
)


# Reverse dictionary

emotion_labels = {
    value: key
    for key, value in emotion_mapping.items()
}



# ----------------------------
# Stopword Handling
# ----------------------------

stop_words = set(stopwords.words("english"))


# Keep emotional words
negation_words = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nobody",
    "nothing",
    "neither",
    "cannot",
    "couldn't",
    "didn't",
    "doesn't",
    "don't",
    "hadn't",
    "hasn't",
    "haven't",
    "isn't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't"
}


stop_words = stop_words - negation_words



# ----------------------------
# Text Cleaning Function
# ----------------------------

def clean_text(text):

    text = text.lower()

    text = text.translate(
        str.maketrans(
            '',
            '',
            string.punctuation
        )
    )

    text = ''.join(
        i for i in text 
        if not i.isdigit()
    )

    text = emoji.replace_emoji(
        text,
        replace=""
    )

    return text


# ----------------------------
# Streamlit UI
# ----------------------------

st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)


st.title(
    "😊 Emotion Detection Using NLP"
)


st.write(
    """
    Model: Linear SVM + TF-IDF (Unigram + Bigram)
    """
)



user_input = st.text_area(
    "Enter your sentence:",
    height=150,
    placeholder="Example: I am not feeling good today"
)



if st.button("Predict Emotion"):


    if user_input.strip() == "":

        st.warning(
            "Please enter some text."
        )


    else:

        # Cleaning

        cleaned_text = clean_text(
            user_input
        )


        # TF-IDF transformation

        vector = tfidf_vectorizer.transform(
            [cleaned_text]
        )


        # Prediction

        prediction = svm_model.predict(
            vector
        )[0]


        emotion = emotion_labels[prediction]



        # Display result

        st.success(
            f"Detected Emotion: {emotion.upper()}"
        )


        with st.expander(
            "View processed text"
        ):

            st.write(
                cleaned_text
            )


        # Show confidence score
        # LinearSVC has no predict_proba

        decision = svm_model.decision_function(
            vector
        )


        confidence = (
            max(decision[0]) /
            sum(abs(decision[0]))
        ) * 100


        st.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        sample = [
    "I am extremely happy today"
]


