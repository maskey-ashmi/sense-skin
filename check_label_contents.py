
import os

def check_labels(path):
    print(f"\nChecking labels in {path}...")
    label_files = os.listdir(os.path.join(path, "labels"))[:5]  # First 5 label files
    for label_file in label_files:
        if label_file.endswith(".txt"):
            with open(os.path.join(path, "labels", label_file), "r") as f:
                content = f.read()
                print(f"\n{label_file}:")
                print(content)

check_labels(r"d:\skin_project - Copy\dataset\train")
check_labels(r"d:\skin_project - Copy\data-2\train")
