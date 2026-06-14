
import os

def check_structure(path, name):
    print(f"\n=== Checking {name} ===")
    if not os.path.exists(path):
        print(f"Path doesn't exist!")
        return

    for split in ['train', 'valid', 'test']:
        split_path = os.path.join(path, split)
        if os.path.exists(split_path):
            print(f"\n{split}/ directory contents:")
            contents = os.listdir(split_path)
            print("  ", contents)
            for item in contents:
                item_path = os.path.join(split_path, item)
                if os.path.isdir(item_path):
                    sub_items = os.listdir(item_path)[:5]  # Show first 5 items
                    print(f"    {item}/ (first 5 items): {sub_items}")

# Check both datasets
check_structure(r"d:\skin_project - Copy\dataset", "dataset")
check_structure(r"d:\skin_project - Copy\data-2", "data-2")
