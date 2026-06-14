
import os
import tensorflow as tf

base_dir = r"C:\Users\Ashmi\.cache\kagglehub\datasets\tiswan14\acne-dataset-image\versions\1\AcneDataset"
train_dir = os.path.join(base_dir, "train")
valid_dir = os.path.join(base_dir, "valid")
test_dir  = os.path.join(base_dir, "test")

print("base_dir:", base_dir)
print("base_dir exists?", os.path.exists(base_dir))
print("train_dir:", train_dir)
print("train_dir exists?", os.path.exists(train_dir))
if os.path.exists(train_dir):
    print("train_dir contents:", os.listdir(train_dir))

BATCH_SIZE = 32
IMAGE_SIZE = 128

print("\nLoading train dataset...")
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir, label_mode='int', image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE, shuffle=True
)

print("Successfully loaded train dataset!")
print("Classes:", train_ds.class_names)
