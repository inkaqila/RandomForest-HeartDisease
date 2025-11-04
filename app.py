from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Muat model dan dataset
model = joblib.load("model_rf.pkl")
df = pd.read_csv("heart.csv")

# Pisahkan fitur dan target
X = df.drop("target", axis=1)
columns = X.columns.tolist()

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    advice = ""
    prob = None
    data = {}

    if request.method == "POST":
        # Tombol isi otomatis
        if "autofill_healthy" in request.form:
            example = df[df["target"] == 0].iloc[0].drop("target").to_dict()
        elif "autofill_sick" in request.form:
            example = df[df["target"] == 1].iloc[0].drop("target").to_dict()
        else:
            example = {col: float(request.form.get(col, 0)) for col in columns}

        input_df = pd.DataFrame([example])

        # Prediksi
        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1] * 100

        if pred == 1:
            prediction = f"❤️ Berisiko Penyakit Jantung (Keyakinan: {prob:.2f}%)"
            advice = "Segera konsultasi ke dokter, hindari rokok, jaga berat badan, dan rutin berolahraga."
        else:
            prediction = f"💚 Tidak Berisiko Penyakit Jantung (Keyakinan: {prob:.2f}%)"
            advice = "Tetap jaga pola makan sehat, olahraga teratur, dan periksa kesehatan berkala."

        return render_template(
            "index.html",
            columns=columns,
            data=example,
            prediction=prediction,
            advice=advice,
        )

    return render_template("index.html", columns=columns, data=None, prediction=None)

if __name__ == "__main__":
    from os import environ
    app.run(host="0.0.0.0", port=int(environ.get("PORT", 5000)))
