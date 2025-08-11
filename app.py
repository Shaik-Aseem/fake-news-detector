from flask import Flask, render_template, request
import joblib


app = Flask(__name__)
MODEL_FILE = "model.joblib"

model = joblib.load(MODEL_FILE)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    probability = None
    if request.method == 'POST':
        text = request.form['news_text']
        if text.strip():
            pred = model.predict([text])[0]
            prob = model.predict_proba([text])[0][1]
            prediction = "FAKE" if pred == 1 else "REAL"
            probability = f"{prob:.3f}"
    return render_template('index.html', prediction=prediction, probability=probability)

import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
