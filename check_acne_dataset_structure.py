
import os

acne_path = r"C:\Users\Ashmi\.cache\kagglehub\datasets\tiswan14\acne-dataset-image\versions\1\AcneDataset"

for split in ['train', 'valid', 'test']:
    split_path = os.path.join(acne_path, split)
    print(f"\n{split}/ directory contents:")
    print(os.listdir(split_path))
