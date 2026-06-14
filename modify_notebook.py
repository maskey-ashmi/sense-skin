
import json

# Load the notebook
with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# --------------------------
# 1. Add GPU check after Cell 3 (cell index 3)
# --------------------------
gpu_check_code = """import tensorflow as tf

# Check GPU availability
print("GPUs Available:", len(tf.config.list_physical_devices('GPU')))
print("GPU Details:", tf.config.list_physical_devices('GPU'))

# TensorFlow automatically uses GPU if available, but you can explicitly set it:
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled")
    except RuntimeError as e:
        print(e)
"""

gpu_check_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in gpu_check_code.strip().split("\n")]
}

nb['cells'].insert(4, gpu_check_cell)  # Insert after cell 3


# --------------------------
# 2. Replace Cell 26 (now cell index 27 because we added one cell earlier) with MobileNetV2 model
# --------------------------
mobilenet_code = """from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D

# Load pretrained base model (MobileNetV2 is lightweight, ResNet50 for higher accuracy)
base_model = MobileNetV2(input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # Freeze base layers initially

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    Dropout(0.5),
    Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
"""

# Now cell 27 is the original cell 26
nb['cells'][27]['source'] = [line + "\n" for line in mobilenet_code.strip().split("\n")]
nb['cells'][27]['outputs'] = []
nb['cells'][27]['execution_count'] = None


# --------------------------
# 3. Add fine-tuning code after test evaluation (original cell 30, now cell 31)
# --------------------------
finetune_code = """# Unfreeze last few layers of base model
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False


# Recompile with lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)


# Continue training
history_ft = model.fit(
    balanced_ds,
    validation_data=valid_ds,
    epochs=10,
    class_weight=class_weight_dict,
    callbacks=[early_stop, lr_scheduler],
    verbose=2
)
"""

finetune_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in finetune_code.strip().split("\n")]
}

nb['cells'].insert(32, finetune_cell)


# Save modified notebook
with open('acne-classification-using-cnn.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook modified successfully!")
