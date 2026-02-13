from flask import Flask, request, render_template
import pickle
import numpy as np

# Load the trained model and vectorizer
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

app = Flask(__name__)

@app.route('/')
def home():
    # Render the form (no prediction yet)
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    # Get the review text from the form
    review_text = request.form['review']
    
    # Transform the text using the saved vectorizer
    review_tfidf = vectorizer.transform([review_text])
    
    # Predict class and probability
    pred_class = model.predict(review_tfidf)[0]          # 0 = negative, 1 = positive
    pred_prob = model.predict_proba(review_tfidf)[0]     # probabilities for [neg, pos]
    
    # Convert to human-readable
    sentiment = 'Positive' if pred_class == 1 else 'Negative'
    confidence = round(np.max(pred_prob) * 100, 2)
    
    return render_template('index.html',
                           prediction=sentiment,
                           confidence=confidence)

import os
app = Flask(__name__)

@app.route('/debug')
def debug():
    cwd = os.getcwd()
    template_dir = app.template_folder
    files_in_templates = os.listdir(template_dir) if os.path.exists(template_dir) else ["Nothing found"]
    return f"""
    Current working directory: {cwd}<br>
    Template folder: {template_dir}<br>
    Files in templates: {files_in_templates}
    """

# ... rest of your routes
if __name__ == '__main__':
    app.run(debug=True)