
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load pipeline (TF-IDF + Logistic Regression)
model = joblib.load("models/sms_model.joblib")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    proba = None
    text = ""
    if request.method == "POST":
        text = request.form.get("message", "")
        if text.strip():
            pred = model.predict([text])[0]
            try:
                probas = model.predict_proba([text])[0]
                proba = float(max(probas))
            except Exception:
                proba = None
            prediction = pred
    return render_template("index.html", prediction=prediction, proba=proba, text=text)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
