from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import sqlite3
import os
import json
import re
import sys
from collections import Counter

# NLTK for stop words and tokenization
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Scikit-learn for Topic Modeling
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import NMF

# --- NLTK Data Download Checks ---
try:
    nltk.data.find('corpora/stopwords')
except:
    print("NLTK stopwords not found. Attempting to download...", file=sys.stderr)
    try:
        nltk.download('stopwords')
        print("NLTK stopwords downloaded.", file=sys.stderr)
    except Exception as e:
        print(f"Error downloading NLTK stopwords: {e}", file=sys.stderr)

try:
    nltk.data.find('corpora/wordnet')
except:
    print("NLTK wordnet not found. Attempting to download...", file=sys.stderr)
    try:
        nltk.download('wordnet')
        nltk.download('omw-1.4')
        print("NLTK wordnet and omw-1.4 downloaded.", file=sys.stderr)
    except Exception as e:
        print(f"Error downloading NLTK wordnet/omw-1.4: {e}", file=sys.stderr)
# --- End NLTK Data Download Checks ---

# --- Flask App Setup ---
app = Flask(__name__)
CORS(app)

DB_PATH = "conflict_dataset.db"


def run_query(query, params=()):
    """Connects to the SQLite database, executes a query, and returns a DataFrame."""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Database not found at {DB_PATH}. Please ensure it's in the correct location.")
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


# --- Endpoint: Root ---
@app.route("/")
def root():
    return jsonify({
        "status": "OK",
        "message": "Conflict Data API is running.",
        "endpoints": [
            "/conflicts",
            "/top-burden",
            "/country-network",
            "/pulse-data-processed",
            "/countries",
            "/conflict-narratives-by-topic",
            "/conflict-word-network",
            "/conflict-examples-by-word"
        ]
    })


# --- Endpoint: Conflicts ---
@app.route("/conflicts")
def get_conflicts():
    limit = int(request.args.get("limit", 100000))
    query = """
        SELECT * FROM conflict_events 
        WHERE CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025 
        LIMIT ?
    """
    df = run_query(query, (limit,))
    return df.to_json(orient="records")


# --- Endpoint: Top Burden ---
@app.route("/top-burden")
def top_burden():
    limit = int(request.args.get("limit", 20))
    query = """
        SELECT country, MAX(burden_score) as burden_score
        FROM conflict_events
        WHERE CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
        GROUP BY country
        ORDER BY burden_score DESC
        LIMIT ?
    """
    df = run_query(query, (limit,))
    return df.to_json(orient="records")


# --- Endpoint: Country Network ---
@app.route("/country-network")
def country_network():
    query = """
        SELECT country, side_a, side_b, latitude, longitude
        FROM conflict_events
        WHERE CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
        AND side_a IS NOT NULL AND side_b IS NOT NULL
    """
    df = run_query(query)
    df = df[df['side_b'].str.strip() != ""]
    df['country_a'] = df['country']
    df['country_b'] = df['side_b'].apply(lambda x: x if x != "" else None)
    grouped = df.groupby(['country_a', 'country_b']).agg({
        'latitude': 'mean',
        'longitude': 'mean'
    }).reset_index().dropna()
    return grouped.to_json(orient='records')


# --- Endpoint: Pulse Data ---
@app.route("/pulse-data-processed")
def get_processed_pulse_data():
    query = """
        SELECT country, event_date, deaths 
        FROM conflict_events 
        WHERE CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
    """
    df = run_query(query)
    df['event_date'] = pd.to_datetime(df['event_date'])
    top_countries_by_deaths = df.groupby('country')['deaths'].sum().nlargest(5).index.tolist()

    if not top_countries_by_deaths:
        return jsonify([])

    df_pulse = df[df['country'].isin(top_countries_by_deaths)].copy()
    weekly_deaths = (
        df_pulse.groupby(['country', pd.Grouper(key='event_date', freq='W')])['deaths']
        .sum().reset_index().rename(columns={'deaths': 'weekly_deaths'})
    )
    all_weeks = pd.date_range(
        start=weekly_deaths['event_date'].min(),
        end=weekly_deaths['event_date'].max(),
        freq='W'
    )
    full_pulse = (
        pd.MultiIndex.from_product([top_countries_by_deaths, all_weeks],
                                   names=['country', 'event_date']).to_frame(index=False)
        .merge(weekly_deaths, on=['country', 'event_date'], how='left')
        .fillna({'weekly_deaths': 0})
    )
    full_pulse['smoothed_deaths'] = (
        full_pulse.groupby('country')['weekly_deaths']
        .transform(lambda x: x.rolling(window=4, min_periods=1).mean())
    )

    def normalize(x):
        max_val = x.max()
        return x / max_val if max_val > 0 else x

    full_pulse['pulse_value'] = (
        full_pulse.groupby('country')['smoothed_deaths']
        .transform(normalize)
    )
    pulse_data = full_pulse[['country', 'event_date', 'pulse_value', 'weekly_deaths']]
    return pulse_data.to_json(orient='records')


# --- Endpoint: Countries ---
@app.route("/countries")
def get_countries():
    query = """
        SELECT DISTINCT country 
        FROM conflict_events 
        WHERE CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025 
        ORDER BY country
    """
    df = run_query(query)
    return jsonify(sorted(df["country"].dropna().unique().tolist()))


# --- NLP Setup ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(tokens)


# --- Endpoint: Conflict Narratives by Topic ---
@app.route("/conflict-narratives-by-topic")
def get_conflict_narratives_by_topic():
    try:
        query = """
            SELECT conflict_name, country, deaths, event_type, event_date
            FROM conflict_events
            WHERE conflict_name IS NOT NULL AND conflict_name != ''
            AND CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
        """
        df = run_query(query)
        if df.empty:
            return jsonify({"events": [], "topics": [], "error": "No data found."})

        df['cleaned_text'] = df['conflict_name'].apply(preprocess_text)
        df = df[df['cleaned_text'].str.strip() != '']
        if df.empty:
            return jsonify({"events": [], "topics": [], "error": "All text filtered out after cleaning."})

        vectorizer = TfidfVectorizer(max_df=0.95, min_df=5, stop_words='english')
        try:
            tfidf = vectorizer.fit_transform(df['cleaned_text'])
        except ValueError as ve:
            return jsonify({"events": [], "topics": [], "error": f"TF-IDF error: {ve}"})

        num_topics = min(8, tfidf.shape[0])
        if num_topics == 0:
            return jsonify({"events": [], "topics": [], "error": "Too few samples for topic modeling."})

        nmf_model = NMF(n_components=num_topics, random_state=1, init='nndsvda', tol=1e-3, max_iter=200)
        nmf_model.fit(tfidf)

        topic_proportions = nmf_model.transform(tfidf)
        df['dominant_topic'] = topic_proportions.argmax(axis=1)

        feature_names = vectorizer.get_feature_names_out()
        topics_info = []

        for topic_idx, topic in enumerate(nmf_model.components_):
            top_words = [feature_names[i] for i in topic.argsort()[:-11:-1]]
            topic_events_df = df[df['dominant_topic'] == topic_idx]
            examples = topic_events_df.sample(min(5, len(topic_events_df)), random_state=1) \
                if not topic_events_df.empty else pd.DataFrame()
            topics_info.append({
                "id": topic_idx,
                "keywords": top_words,
                "representative_conflicts": examples[['conflict_name', 'country', 'deaths', 'event_type', 'event_date']]
                .to_dict(orient='records'),
                "prevalent_countries": topic_events_df['country'].value_counts().nlargest(5).index.tolist(),
                "average_deaths": round(topic_events_df['deaths'].mean() or 0, 2)
            })

        return jsonify({
            "events": df[['conflict_name', 'country', 'deaths', 'event_type', 'event_date', 'dominant_topic']]
            .to_dict(orient='records'),
            "topics": topics_info
        })

    except Exception as e:
        print(f"Unhandled error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        return jsonify({"error": f"Server-side error: {e}"}), 500


# --- Endpoint: Conflict Word Network ---
@app.route("/conflict-word-network")
def get_conflict_word_network():
    query = """
        SELECT conflict_name 
        FROM conflict_events 
        WHERE conflict_name IS NOT NULL AND conflict_name != ''
        AND CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
    """
    df = run_query(query)
    if df.empty:
        return jsonify({"words": [], "links": [], "examples": []})

    df['cleaned_text'] = df['conflict_name'].apply(preprocess_text)
    all_words = []
    for text in df['cleaned_text']:
        all_words.extend(text.split())

    word_counts = Counter(all_words)
    top_words = [word for word, count in word_counts.most_common(200) if count > 10]
    word_data = [{"text": word, "size": word_counts[word]} for word in top_words]

    return jsonify({
        "words": word_data
    })


# --- Endpoint: Conflict Examples by Word ---
@app.route("/conflict-examples-by-word")
def get_conflict_examples_by_word():
    word = request.args.get("word")
    if not word:
        return jsonify({"error": "Word parameter is required"}), 400

    query = """
        SELECT conflict_name, country, deaths, event_type, event_date
        FROM conflict_events
        WHERE conflict_name IS NOT NULL AND conflict_name != ''
        AND CAST(strftime('%Y', event_date) AS INTEGER) BETWEEN 2016 AND 2025
    """
    df = run_query(query)
    filtered_df = df[df['conflict_name'].str.contains(word, case=False, na=False)]
    return filtered_df.to_json(orient="records")


# --- Run Flask App ---
if __name__ == "__main__":
    app.run(debug=True, port=5000)
