import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D,
    Dense, Flatten, Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping
import tensorflow_datasets as tfds

# ===============================
# 1. LOAD EMNIST LETTERS
# ===============================
print("⏳ Loading EMNIST Letters dataset...")

(ds_train, ds_test), ds_info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

NUM_CLASSES = 26  # A–Z

# ===============================
# 2. PREPROCESS FUNCTION
# ===============================
def preprocess(image, label):
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, -1)   # (28,28,1)

    label = label - 1                   # EMNIST labels: 1–26 → 0–25
    label = tf.one_hot(label, NUM_CLASSES)

    return image, label

ds_train = ds_train.map(preprocess).shuffle(10000).batch(128).prefetch(tf.data.AUTOTUNE)
ds_test  = ds_test.map(preprocess).batch(128).prefetch(tf.data.AUTOTUNE)

# ===============================
# 3. BUILD CNN MODEL
# ===============================
model = Sequential([
    Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(64, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(),

    Conv2D(128, (3,3), activation="relu"),
    BatchNormalization(),
    MaxPooling2D(),

    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.4),
    Dense(NUM_CLASSES, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ===============================
# 4. TRAIN MODEL
# ===============================
early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True
)

print("🚀 Training started...")

history = model.fit(
    ds_train,
    validation_data=ds_test,
    epochs=15,
    callbacks=[early_stop]
)

# ===============================
# 5. EVALUATE MODEL
# ===============================
test_loss, test_acc = model.evaluate(ds_test, verbose=0)
print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")

# ===============================
# 6. SAVE MODEL
# ===============================
model.save("letter_model.keras")
print("💾 Model saved as letter_model.keras")

# ===============================
# 7. PLOT ACCURACY
# ===============================
plt.plot(history.history["accuracy"], label="Train")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()
