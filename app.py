# app.py
from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Initialize the Flask app
app = Flask(__name__)

# Load the trained pipeline
model = joblib.load("monthly_spending_pipeline.pkl")

@app.route('/')
def home():
    return "Welcome to Customer Monthly Spend Forecast API (Deployed on Render!)"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        category = data.get('category')
        month_index = data.get('month_index')

        # Create a DataFrame for prediction
        input_df = pd.DataFrame({'category': [category], 'month_index': [month_index]})

        # Make prediction
        prediction = model.predict(input_df)[0]

        return jsonify({'predicted_total_spent': round(float(prediction), 2)})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
