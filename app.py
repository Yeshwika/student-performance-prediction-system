from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load('student_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        hours_studied = float(request.form['hours_studied'])
        attendance = float(request.form['attendance'])
        sleep_hours = float(request.form['sleep_hours'])
        previous_score = float(request.form['previous_score'])
        assignments_completed = float(request.form['assignments_completed'])

        features = np.array([[
            hours_studied,
            attendance,
            sleep_hours,
            previous_score,
            assignments_completed
        ]])

        prediction = model.predict(features)

        if prediction[0] == 1:
            result = 'Good Performance Predicted'
        else:
            result = 'Needs Improvement'

        return render_template('result.html', prediction=result)
    except Exception as e:
        return str(e)

if __name__ == '__main__':
    app.run(debug=True)    
