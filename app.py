from flask import Flask, request, jsonify
import joblib

# cargar el pipeline (TF-IDF + LR)
model = joblib.load("model.pkl")

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify(status="ok")

@app.post("/predict")
def predict():
    payload = request.get_json(force=True)

    # soporta {"text":"..."} o [{"text":"..."}, ...]
    if isinstance(payload, dict) and "text" in payload:
        texts = [payload["text"]]
    elif isinstance(payload, list):
        texts = [item["text"] for item in payload if isinstance(item, dict) and "text" in item]
        if not texts:
            return jsonify(error="Lista vacía o sin 'text'"), 400
    else:
        return jsonify(error="Formato inválido. Usa {'text':'...'} o [{'text':'...'}]"), 400

    preds = model.predict(texts)
    probas = model.predict_proba(texts)[:, 1] if hasattr(model, "predict_proba") else [None]*len(texts)

    return jsonify({
        "prediction": [int(p) for p in preds],
        "confidence": [float(p) if p is not None else None for p in probas]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
