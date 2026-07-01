import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
import json
import pandas as pd
import os

# =====================
# CONFIG
# =====================
IMG_SIZE = (224, 224)   # MobileNetV2 standard
BATCH_SIZE = 32
EPOCHS = 10
DATASET_DIR = "dataset"
PLOT_DIR = "plots"

os.makedirs(PLOT_DIR, exist_ok=True)

# =====================
# DATA GENERATORS
# =====================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.2,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    f"{DATASET_DIR}/train",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_test_datagen.flow_from_directory(
    f"{DATASET_DIR}/validation",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_gen = val_test_datagen.flow_from_directory(
    f"{DATASET_DIR}/test",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

NUM_CLASSES = train_gen.num_classes
print("Classes:", train_gen.class_indices)

# =====================
# BASE MODEL
# =====================
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # freeze base model

# =====================
# CUSTOM HEAD
# =====================
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================
# TRAIN
# =====================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS
)

# =====================
# SAVE MODEL
# =====================
model.save("tomato_mobilenetv2.keras")

# =====================
# SAVE ARCHITECTURE
# =====================
with open("model_architecture.json", "w") as f:
    f.write(model.to_json())

plot_model(
    model,
    to_file="model_architecture.png",
    show_shapes=True,
    show_layer_names=True
)

# =====================
# SAVE HISTORY
# =====================
with open("training_history.json", "w") as f:
    json.dump(history.history, f, indent=4)

pd.DataFrame(history.history).to_csv(
    "training_history.csv", index=False
)

# =====================
# EVALUATE
# =====================
test_loss, test_acc = model.evaluate(test_gen)
print(f"Test Accuracy: {test_acc:.4f}")

# =====================
# PLOTS
# =====================
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Accuracy vs Epochs")
plt.savefig(f"{PLOT_DIR}/accuracy.png")
plt.close()

plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss vs Epochs")
plt.savefig(f"{PLOT_DIR}/loss.png")
plt.close()

print("✅ Transfer learning model, architecture & history saved")
