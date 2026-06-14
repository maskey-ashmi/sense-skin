
import kagglehub
import os

print("Downloading Kaggle dataset...")
path = kagglehub.dataset_download("tiswan14/acne-dataset-image")

print(f"\nDataset downloaded successfully to: {path}")
print("\nDirectory contents:")
print(os.listdir(path))
