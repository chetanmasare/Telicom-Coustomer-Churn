from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))

@app.route('/')
def home():
    return render_template('input.html')

@app.route('/predict', methods=['POST'])
def predict():

    user_data = {
        "SeniorCitizen": request.form["SeniorCitizen"],
        "Partner": request.form["Partner"],
        "Dependents": request.form["Dependents"],
        "tenure": request.form["tenure"],
        "InternetService": request.form["InternetService"],
        "OnlineSecurity": request.form["OnlineSecurity"],
        "TechSupport": request.form["TechSupport"],
        "Contract": request.form["Contract"],
        "MonthlyCharges": request.form["MonthlyCharges"]
    }

    df = pd.DataFrame([user_data])


    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = encoder.fit_transform(df[col])

    prediction = model.predict(df)[0]

    result = "❌ Customer Will Churn" if prediction == 1 else "✔ Customer Will Stay"

    return render_template('result.html', result=result)

if __name__ == "__main__":
    app.run(debug=True)
