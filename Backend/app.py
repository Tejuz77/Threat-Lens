from flask import Flask, request, jsonify, make_response
import joblib
from urllib.parse import urlparse

app = Flask(__name__)

@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        response = make_response()
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return response

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


url_model = joblib.load("url_phishing_model.pkl")
email_model = joblib.load("email_phishing_model.pkl")
email_vectorizer = joblib.load("email_vectorizer.pkl")


def extract_url_features(url):
    parsed = urlparse(url)
    return [
        len(url),
        len(parsed.hostname) if parsed.hostname else 0,
        len(parsed.path),
        len(parsed.query),
        url.count("."),
        url.count("-"),
        url.count("_"),
        len(parsed.hostname.split(".")) - 2 if parsed.hostname else 0,
        1 if "@" in url else 0,
        url.count("%"),
        sum(c.isdigit() for c in url),
        0, 0, 0, 0, 0
    ]


@app.route("/analyze-url", methods=["POST", "OPTIONS"])
def analyze_url():
    data = request.get_json()
    url = data.get("url", "")

    features = extract_url_features(url)
    pred = url_model.predict([features])[0]
    proba = url_model.predict_proba([features])[0]
    conf = proba[1] if pred == 1 else proba[0]

    return jsonify({
        "result": "Phishing" if pred == 1 else "Legitimate",
        "confidence": round(conf * 100, 2)
    })


@app.route("/analyze-email", methods=["POST", "OPTIONS"])
def analyze_email():
    data = request.get_json()
    email = data.get("email", "")

    vec = email_vectorizer.transform([email])
    pred = email_model.predict(vec)[0]
    proba = email_model.predict_proba(vec)[0]
    conf = proba[1] if pred == 1 else proba[0]

    return jsonify({
        "result": "Phishing" if pred == 1 else "Legitimate",
        "confidence": round(conf * 100, 2)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
