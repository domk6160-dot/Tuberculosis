import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models

# ---------- พารามิเตอร์ ----------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

# ---------- เตรียม Dataset ----------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=10,
    zoom_range=0.1,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    "combined_dataset",   # <-- โฟลเดอร์ที่รวม Normal / Tuberculosis
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    "combined_dataset",
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="validation"
)

# ---------- สร้างโมเดล MobileNetV2 ----------
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # Freeze

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid")
])

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# ---------- เทรน ----------
history = model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# ---------- บันทึกโมเดล ----------
model.save("tb_xray_detector.h5")
print("✅ บันทึกโมเดลเรียบร้อย tb_xray_detector.h5")
