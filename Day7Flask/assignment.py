# Deploy a different machine learning model and build a web service around it.

# Step 1: Train and Save the Machine Learning Model
# Import necessary libraries
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# Load the Iris dataset
iris = load_iris()
X, y = iris.data, iris.target

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the model to a file using joblib
joblib.dump(model, 'iris_model.pkl')


#Step 2: Build the Flask API
from flask import Flask, request, jsonify
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load the trained model
model = joblib.load('iris_model.pkl')

# Define the predict route
@app.route('/predict', methods=['POST'])
def predict():
    # Get the input features from the request body
    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)

    # Make prediction using the loaded model
    prediction = model.predict(features)
    iris_species = ['setosa', 'versicolor', 'virginica']
    predicted_species = iris_species[prediction[0]]

    # Return the prediction as a JSON response
    return jsonify({'prediction': predicted_species})

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)






#Extend the Flask app to handle multiple predictions at once by allowing the user to upload a file (e.g., a CSV of emails).

from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
import os

# Initialize Flask app
app = Flask(__name__)

# Set a folder for uploaded files
UPLOAD_FOLDER = './uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the trained model
model = joblib.load('iris_model.pkl')

# Function to process uploaded CSV and make predictions
def process_csv(file_path):
    # Read the CSV file into a DataFrame
    data = pd.read_csv(file_path)

    # Assuming the CSV has four columns for the Iris features
    # (sepal length, sepal width, petal length, petal width)
    features = data.values

    # Make predictions for each row in the CSV
    predictions = model.predict(features)
    
    # Map predictions to Iris species names
    iris_species = ['setosa', 'versicolor', 'virginica']
    predicted_species = [iris_species[pred] for pred in predictions]

    # Return the predictions as a list
    return predicted_species

# Define a route for file upload and processing
@app.route('/predict-file', methods=['POST'])
def predict_file():
    # Check if a file is part of the request
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    # If no file is selected or file is empty
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Save the uploaded file to the upload folder
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    # Process the CSV file and get predictions
    predictions = process_csv(file_path)

    # Return the predictions as JSON
    return jsonify({'predictions': predictions})

# Run the Flask app
if __name__ == '__main__':
    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    app.run(debug=True)




#Add more features to the web interface, such as model confidence scores or visualizations of the predictions.

from flask import Flask, request, jsonify, render_template, send_file
import joblib
import numpy as np
import pandas as pd
from werkzeug.utils import secure_filename
import os
import matplotlib.pyplot as plt

# Initialize Flask app
app = Flask(__name__)

# Set a folder for uploaded files
UPLOAD_FOLDER = './uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load the trained model
model = joblib.load('iris_model.pkl')

# Function to process uploaded CSV and make predictions with confidence scores
def process_csv(file_path):
    # Read the CSV file into a DataFrame
    data = pd.read_csv(file_path)

    # Assuming the CSV has four columns for the Iris features
    features = data.values

    # Make predictions and get confidence scores (probabilities) for each row
    predictions = model.predict(features)
    confidence_scores = model.predict_proba(features)

    # Map predictions to Iris species names
    iris_species = ['setosa', 'versicolor', 'virginica']
    predicted_species = [iris_species[pred] for pred in predictions]

    # Return both predictions and confidence scores
    return predicted_species, confidence_scores

# Define a route for file upload and processing
@app.route('/predict-file', methods=['POST'])
def predict_file():
    # Check if a file is part of the request
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    # If no file is selected or file is empty
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Save the uploaded file to the upload folder
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    # Process the CSV file and get predictions and confidence scores
    predictions, confidence_scores = process_csv(file_path)

    # Render the predictions and scores on an HTML page
    return render_template('results.html', predictions=predictions, confidence_scores=confidence_scores)

# Route to display visualizations
@app.route('/plot/<int:row_index>')
def plot(row_index):
    # Load the confidence scores from the most recent upload
    confidence_scores = np.load('./uploads/confidence_scores.npy')

    # Create a bar plot for the confidence scores of a specific row
    species = ['setosa', 'versicolor', 'virginica']
    plt.figure(figsize=(6, 4))
    plt.bar(species, confidence_scores[row_index], color=['blue', 'green', 'orange'])
    plt.title(f"Confidence Scores for Prediction {row_index + 1}")
    plt.ylabel('Confidence Score')

    # Save the plot to a file and serve it as an image
    plot_path = f'./uploads/plot_{row_index}.png'
    plt.savefig(plot_path)
    plt.close()

    return send_file(plot_path, mimetype='image/png')

# Run the Flask app
if __name__ == '__main__':
    # Ensure the upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    
    app.run(debug=True)