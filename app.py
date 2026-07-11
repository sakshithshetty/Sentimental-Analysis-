from flask import Flask, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ------------------------------
# Sample Dataset
# ------------------------------
data = {
    "review": [
        "I love this product",
        "Amazing quality",
        "Excellent service",
        "Very happy with this",
        "Highly recommended",
        "Worst product",
        "Very bad experience",
        "Waste of money",
        "Poor quality",
        "I hate this",
        "It is okay",
        "Average product",
        "Nothing special",
        "Fine",
        "Can be better"
    ],
    "sentiment": [
        "Positive",
        "Positive",
        "Positive",
        "Positive",
        "Positive",
        "Negative",
        "Negative",
        "Negative",
        "Negative",
        "Negative",
        "Neutral",
        "Neutral",
        "Neutral",
        "Neutral",
        "Neutral"
    ]
}

df = pd.DataFrame(data)

# ------------------------------
# Train Model
# ------------------------------
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["review"])
y = df["sentiment"]

model = LogisticRegression()
model.fit(X, y)

# ------------------------------
# Flask App
# ------------------------------
app = Flask(__name__)

HTML = """
<!DOCTYPE html>
<html>
<head>
<title>Sentiment Analysis</title>
<style>
body{
font-family:Arial;
background:#f4f4f4;
text-align:center;
padding:50px;
}
textarea{
width:500px;
height:150px;
font-size:18px;
padding:10px;
}
button{
padding:10px 30px;
font-size:18px;
margin-top:20px;
}
.result{
margin-top:30px;
font-size:25px;
color:green;
}
</style>
</head>
<body>

<h1>Sentiment Analysis using Machine Learning</h1>

<form method="POST">

<textarea name="review" placeholder="Enter your review..." required></textarea><br>

<button type="submit">Predict</button>

</form>

%s

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""

    if request.method == "POST":
        review = request.form["review"]

        vector = vectorizer.transform([review])

        prediction = model.predict(vector)[0]

        result = f"<div class='result'>Prediction: {prediction}</div>"

    return HTML % result

if __name__ == "__main__":
    app.run(debug=True)