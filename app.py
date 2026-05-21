from flask import Flask, render_template, request, jsonify
import base64
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from PIL import Image
import io

app = Flask(__name__)

# ===============================
# Load model once
# ===============================
print("⏳ Loading model...")
model = load_model("letter_model.keras")
print("✅ Model loaded")
print("🔍 Model output shape:", model.output_shape)

CLASSES = [chr(i) for i in range(65, 91)]  # A-Z


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/guess", methods=["POST"])
def guess():
    try:
        data = request.json
        image_b64 = data.get("image")

        if not image_b64:
            raise ValueError("No image received")

        # Remove base64 header
        if "," in image_b64:
            image_b64 = image_b64.split(",")[1]

        image_b64 += "=" * (-len(image_b64) % 4)

        # Decode base64 → PIL → NumPy
        image_bytes = base64.b64decode(image_b64)
        image = Image.open(io.BytesIO(image_bytes)).convert("L")
        img = np.array(image)

        if img.size == 0:
            raise ValueError("Empty image")

        # ===============================
        # PREPROCESSING
        # ===============================

        # Invert colors
        img = 255 - img

        # Threshold to make strokes clear
        _, img = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

        # Find letter bounding box
        coords = cv2.findNonZero(img)
        
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            img = img[y:y+h, x:x+w]

        # Make square canvas
        size = max(w, h)
        square = np.zeros((size, size), dtype=np.uint8)

        x_offset = (size - w) // 2
        y_offset = (size - h) // 2

        square[y_offset:y_offset+h, x_offset:x_offset+w] = img

        # Resize to model input
        img = cv2.resize(square, (28, 28))

        # EMNIST orientation correction
        img = np.rot90(img)
        img = np.fliplr(img)

        # Normalize
        img = img.astype("float32") / 255.0

        # Add batch dimension
        img = img.reshape(1, 28, 28, 1)

        # ===============================
        # Prediction
        # ===============================
        preds = model.predict(img, verbose=0)[0]

        top = preds.argsort()[-3:][::-1]

        suggestions = []
        for i in top:
            suggestions.append({
                "word": CLASSES[i],
                "score": float(preds[i])
            })

        # Confidence rejection
        best_score = suggestions[0]["score"]
        if best_score < 0.5:
            return jsonify({
                "suggestions": [
                    {"word": "?", "score": best_score}
                ]
            })

        print("🔮 Predictions:", suggestions)
        return jsonify({"suggestions": suggestions})

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)