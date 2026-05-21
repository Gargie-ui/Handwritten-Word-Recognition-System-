import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# -------------------------------
# 1️⃣ Load EMNIST Letters dataset
# -------------------------------

print("⏳ Loading EMNIST Letters Dataset...")

(ds_train, ds_test), ds_info = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True,
    with_info=True
)

# -------------------------------
# 2️⃣ Convert dataset to NumPy
# -------------------------------

def dataset_to_numpy(ds):

    images = []
    labels = []

    for img, label in tfds.as_numpy(ds):

        images.append(img)
        labels.append(label - 1)   # convert labels 1-26 → 0-25

    return np.array(images), np.array(labels)


x_train, y_train = dataset_to_numpy(ds_train)
x_test, y_test = dataset_to_numpy(ds_test)

print("Train:", x_train.shape, y_train.shape)
print("Test :", x_test.shape, y_test.shape)

# -------------------------------
# 3️⃣ Fix EMNIST orientation
# -------------------------------

def preprocess(images):

    # rotate
    images = np.rot90(images, k=1, axes=(1,2))

    # flip horizontally
    images = np.flip(images, axis=2)

    # normalize
    images = images.astype("float32") / 255.0

    return images


x_train = preprocess(x_train)
x_test = preprocess(x_test)

# -------------------------------
# 4️⃣ Build CNN Model
# -------------------------------

model = Sequential([

    Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation="relu"),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(128, activation="relu"),
    Dropout(0.3),

    Dense(26, activation="softmax")
])

# -------------------------------
# 5️⃣ Compile Model
# -------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# 6️⃣ Train Model
# -------------------------------

model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=128,
    validation_data=(x_test, y_test)
)

# -------------------------------
# 7️⃣ Evaluate Model
# -------------------------------

test_loss, test_acc = model.evaluate(x_test, y_test)

print("\n✅ Test Accuracy:", test_acc)

# -------------------------------
# 8️⃣ Save Model
# -------------------------------

model.save("letter_model.keras")

print("🎉 Model saved as letter_model.keras")