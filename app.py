import pandas as pd
import nltk
import re
import joblib
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download stopwords
nltk.download('stopwords')

app = Flask(__name__)

# ------------------------
# Stopwords (load once)
# ------------------------
stop_words = set(stopwords.words('english'))

# Keep important words
stop_words.discard("not")
stop_words.discard("no")
stop_words.discard("never")

# ------------------------
# Text Cleaning Function
# ------------------------
def clean_text(text):
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# ------------------------
# Train Model (only first time)
# ------------------------
try:
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    print("Model loaded successfully!")

except:
    print("Training model...")

    # Load dataset
    data = pd.read_csv("IMDB Dataset.csv")

    # OPTIONAL: use smaller dataset for faster training
    data = data.sample(10000, random_state=42)

    # Check balance
    print(data['sentiment'].value_counts())

    # Clean text
    data['review'] = data['review'].apply(clean_text)

    # Features & labels
    X = data['review']
    y = data['sentiment'].map({'positive': 1, 'negative': 0})

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Vectorization
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # Accuracy check
    X_test_vec = vectorizer.transform(X_test)
    accuracy = model.score(X_test_vec, y_test)
    print("Accuracy:", accuracy)

    # Save model
    joblib.dump(model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")

    print("Model trained and saved!")

# ------------------------
# Flask Routes
# ------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form["review"]

    # Clean input
    cleaned = clean_text(review)

    # Transform
    vect = vectorizer.transform([cleaned])

    # Predict
    prediction = model.predict(vect)[0]

    # Debug (optional)
    print("Original:", review)
    print("Cleaned:", cleaned)
    print("Prediction:", prediction)

    result = "Positive 😊" if prediction == 1 else "Negative 😞"

    return render_template("index.html", prediction_text=result)

# ------------------------
# Run App
# ------------------------
if __name__ == "__main__":
    app.run(debug=True)