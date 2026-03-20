from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__, template_folder='templates')

# Load model if it exists, otherwise create a dummy one
if os.path.exists('model.pkl'):
    model = pickle.load(open('model.pkl', 'rb'))
else:
    model = None

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not trained yet. Run train_model.py first.'}), 500
    
    data = request.get_json()
    rm = float(data['rm'])
    prediction = model.predict(np.array([[rm]]))[0]
    return jsonify({'price': round(prediction, 2)})

if __name__ == '__main__':
    app.run(debug=True)