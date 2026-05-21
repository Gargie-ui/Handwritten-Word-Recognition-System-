from tensorflow.keras.models import load_model

# Load the Keras model
model = load_model("letter_model.keras")

# Save as H5
model.save("letter_model.h5")

print("✔ Model converted successfully to handwriting_model.h5")
