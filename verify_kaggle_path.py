
import os

path = r"C:\Users\Ashmi\.cache\kagglehub\datasets\tiswan14\acne-dataset-image\versions\1"
print("Checking path:", path)
print("Exists?", os.path.exists(path))
if os.path.exists(path):
    print("Contents:", os.listdir(path))
    acne_path = os.path.join(path, "AcneDataset")
    print("AcneDataset exists?", os.path.exists(acne_path))
    if os.path.exists(acne_path):
        print("AcneDataset contents:", os.listdir(acne_path))
