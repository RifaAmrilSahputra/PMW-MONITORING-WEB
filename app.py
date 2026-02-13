from flask import Flask, render_template, request
import pickle
import numpy as np
import re
import string
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

app = Flask(__name__)

# Load model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = stemmer.stem(text)
    return text

solusi_mapping = {
    "Pendanaan": "Evaluasi mekanisme pencairan dana dan pelatihan manajemen keuangan.",
    "Manajemen Tim": "Pelatihan koordinasi dan manajemen tim.",
    "Produksi": "Pendampingan proses produksi dan pengelolaan bahan baku.",
    "Pemasaran": "Pelatihan digital marketing dan strategi promosi.",
    "Administrasi": "Pendampingan administrasi dan penyederhanaan prosedur."
}

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    solusi = None

    if request.method == "POST":
        teks = request.form["teks"]

        clean = clean_text(teks)
        text_vector = vectorizer.transform([clean]).toarray()

        numeric = scaler.transform([[0, 0, 0]])

        final_input = np.hstack((text_vector, numeric))

        prediction = model.predict(final_input)[0]
        solusi = solusi_mapping.get(prediction, "Solusi belum tersedia")

    return render_template("index.html", prediction=prediction, solusi=solusi)

if __name__ == "__main__":
    app.run(debug=True)
