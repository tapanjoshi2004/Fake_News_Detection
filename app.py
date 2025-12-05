# app.py
import os
import re
import pickle
import streamlit as st
import pandas as pd
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# -------------------------
# Utility: preprocess text
# -------------------------
ps = PorterStemmer()
def ensure_nltk_stopwords():
    try:
        # Importing will raise if not downloaded
        _ = stopwords.words('english')
    except LookupError:
        import nltk
        nltk.download('stopwords')
        _ = stopwords.words('english')
    return set(_)

STOPWORDS = ensure_nltk_stopwords()

def preprocess_text(content: str) -> str:
    """Clean, lowercase, remove non-letters, remove stopwords, stem."""
    content = re.sub('[^a-zA-Z]', ' ', str(content))
    content = content.lower().split()
    content = [ps.stem(word) for word in content if word not in STOPWORDS]
    return ' '.join(content)

# -------------------------
# Train and save functions
# -------------------------
MODEL_PATH = 'fake_news_model.pkl'
VECT_PATH = 'vectorizer.pkl'
DATA_PATH = 'train.csv'  # make sure train.csv is in same folder

def train_and_save():
    """Train model from DATA_PATH and save model + vectorizer to disk."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Required file '{DATA_PATH}' not found in working directory.")

    st.info('Training model (only runs when saved model not found). This may take a while...')
    df = pd.read_csv(DATA_PATH)
    df = df.fillna(' ')
    # Combine fields (author + title). You can add df['text'] = df['content'] if you have it.
    df['content'] = df.get('author', '') + ' ' + df.get('title', '')
    df['content'] = df['content'].apply(preprocess_text)

    X = df['content'].values
    y = df['label'].values

    vector = TfidfVectorizer(max_features=10000)  # limit features for speed
    vector.fit(X)
    X_vec = vector.transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, stratify=y, random_state=2)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # (Optional) compute and show accuracy
    acc = model.score(X_test, y_test)

    # Save to disk
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECT_PATH, 'wb') as f:
        pickle.dump(vector, f)

    st.success(f"Training complete. Model saved. Test accuracy: {acc:.4f}")
    return model, vector

def load_model_and_vector():
    """Load saved model and vectorizer from disk."""
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECT_PATH, 'rb') as f:
        vector = pickle.load(f)
    return model, vector

# -------------------------
# Streamlit app
# -------------------------

def set_bg_color(hex_color):
    """
    Sets the background color of the Streamlit app.
    """
    st.markdown(
         f"""
         <style>
         [data-testid="stAppViewContainer"] {{
             background-color: {hex_color};
         }}
         </style>
         """,
         unsafe_allow_html=True
     )
# set_bg_color("#87CEEB")
set_bg_color("#C0C0C0")


st.set_page_config(page_title="Fake News Detector", layout="centered")
st.title("📰Fake News Detector")

# Check for saved model; if not found, train and save
if os.path.exists(MODEL_PATH) and os.path.exists(VECT_PATH):
    model, vector = load_model_and_vector()
    st.info("Loaded saved model. ✅")
else:
    # Train (this will also save files)
    try:
        model, vector = train_and_save()
    except Exception as e:
        st.error(f"Training failed: {e}")
        st.stop()

# st.write("Enter the news text (title + content or just the article).")
input_text = st.text_area("Paste news article or title here:", height=180)

def predict_text(text: str):
    processed = preprocess_text(text)
    vect = vector.transform([processed])
    pred = model.predict(vect)[0]
    return pred

if st.button("Check News"):
    if not input_text.strip():
        st.warning("Please enter some text.")
    else:
        try:
            pred = predict_text(input_text)
            if pred == 1:
                st.error("🚫 The news is FAKE")
            else:
                st.success("✅ The news is  REAL")
        except Exception as e:
            st.error(f"Prediction error: {e}")
        
