from flask import Flask, request, jsonify, render_template
import pickle
import pandas as pd

# ----------------------------
# 1. Load model and encoders
# ----------------------------
with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    enc_data = pickle.load(f)

encoders = enc_data["encoders"]
scaler = enc_data["scaler"]

# Manually define numeric columns
num_cols = ['Item_price', 'connected_handling_time', 'Response_Time']

# ----------------------------
# 2. Initialize Flask
# ----------------------------
app = Flask(__name__)

# ----------------------------
# 3. Home route
# ----------------------------
@app.route("/")
def home():
    return "<h2>Customer Support CSAT Prediction API</h2>"

# ----------------------------
# 4. Prediction route (POST)
# ----------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json  # Expecting JSON input
        df = pd.DataFrame([data])

        # Encode categorical columns
        for col, le in encoders.items():
            if col in df.columns:
                df[col] = le.transform(df[col].astype(str))

        # Scale numeric columns
        df[num_cols] = scaler.transform(df[num_cols])

        # Predict
        pred = model.predict(df)[0]

        # Shift back label if you subtracted 1 during training
        pred += 1

        return jsonify({"CSAT_Prediction": int(pred)})

    except Exception as e:
        return jsonify({"error": str(e)})

# ----------------------------
# 5. Run the app
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
