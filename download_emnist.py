import tensorflow_datasets as tfds
import tensorflow as tf
import numpy as np

print("⏳ Downloading EMNIST Letters...")

# Load EMNIST Letters
ds_train, ds_test = tfds.load(
    "emnist/letters",
    split=["train", "test"],
    as_supervised=True
)

def dataset_to_numpy(ds):
    images = []
    labels = []
    for img, label in tfds.as_numpy(ds):
        images.append(img)
        labels.append(label - 1)  # EMNIST labels are 1–26 → convert to 0–25
    return np.array(images), np.array(labels)

x_train, y_train = dataset_to_numpy(ds_train)
x_test, y_test = dataset_to_numpy(ds_test)

print("✅ Download complete")
print("Train shape:", x_train.shape)
print("Test shape:", x_test.shape)
print("Classes:", np.unique(y_train))
