import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
INITIAL_EPOCHS = 15       # head-only training
FINE_TUNE_EPOCHS = 15     # fine-tuning on top of that
FINE_TUNE_AT = -30        # unfreeze last 30 layers of EfficientNetB0
SEED = 42

DATA_DIR = Path("dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

train_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True,
    seed=SEED
)

val_ds = keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

if num_classes < 2:
    raise ValueError("At least two disease classes are required.")

if val_ds.class_names != class_names:
    raise ValueError("Training and validation classes do not match.")

with open(MODEL_DIR / "class_names.json", "w") as f:
    json.dump(class_names, f, indent=4)

train_labels = np.concatenate([y.numpy() for _, y in train_ds])
class_counts = np.bincount(train_labels, minlength=num_classes)
total = class_counts.sum()

class_weight = {
    i: total / (num_classes * count) if count > 0 else 1.0
    for i, count in enumerate(class_counts)
}

print("\nClass distribution:")
for name, count in zip(class_names, class_counts):
    print(f"  {name}: {count}")
print()

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
    layers.RandomTranslation(0.05, 0.05),
], name="augmentation")

base_model = keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(*IMG_SIZE, 3)
)

base_model.trainable = False

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6
    ),
]

print("\n=== Phase 1: training classification head ===\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks
)

print("\n=== Phase 2: fine-tuning base model ===\n")

base_model.trainable = True

# Freeze all but the last FINE_TUNE_AT layers.
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False

# Keep BatchNorm layers frozen even in the unfrozen block — this
# matters for EfficientNet specifically and avoids destabilizing
# training with a small fine-tuning dataset.
for layer in base_model.layers[FINE_TUNE_AT:]:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=history.epoch[-1] + 1,
    class_weight=class_weight,
    callbacks=callbacks
)

# Save the final in-memory model.
model.save(MODEL_DIR / "plant_disease_model.keras")

print("\nTraining complete.")
print("Classes:", class_names)
print("Model saved in:", MODEL_DIR.resolve())