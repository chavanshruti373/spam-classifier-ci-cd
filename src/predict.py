import joblib

model = joblib.load("models/spam_model.pkl")

sample_email = ["Congratulations! You won free cash"]

prediction = model.predict(sample_email)

print("Prediction:", prediction[0])