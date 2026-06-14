
#!/usr/bin/env python3
"""
Check Class Distribution in Dataset
Counts the number of instances per class in train/valid/test
"""

import os
from pathlib import Path

YOLO_CLASSES = ['blackheads', 'dark spot', 'nodules', 'papules', 'pustules', 'whiteheads']

def count_classes(labels_dir):
    """Count class instances in a directory of label files"""
    counts = {i: 0 for i in range(len(YOLO_CLASSES))}
    label_files = list(Path(labels_dir).glob('*.txt'))
    
    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 1:
                            class_id = int(parts[0])
                            if 0 <= class_id < len(YOLO_CLASSES):
                                counts[class_id] += 1
        except Exception as e:
            print(f"Warning: Could not read {label_file}: {e}")
    
    return counts

def main():
    project_root = Path(__file__).parent
    gitignore_dir = project_root / ".gitignore"
    
    print("=" * 70)
    print("CLASS DISTRIBUTION IN DATASET")
    print("=" * 70)
    
    splits = ['train', 'valid', 'test']
    total_counts = {i: 0 for i in range(len(YOLO_CLASSES))}
    
    for split in splits:
        labels_dir = gitignore_dir / split / "labels"
        if not labels_dir.exists():
            print(f"\n{split.upper()}: Labels directory not found!")
            continue
        
        print(f"\n{split.upper()}:")
        counts = count_classes(labels_dir)
        
        for class_id in range(len(YOLO_CLASSES)):
            class_name = YOLO_CLASSES[class_id]
            count = counts[class_id]
            total_counts[class_id] += count
            print(f"  {class_name:<15}: {count:>5}")
    
    print("\n" + "=" * 70)
    print("TOTAL DATASET:")
    print("=" * 70)
    for class_id in range(len(YOLO_CLASSES)):
        class_name = YOLO_CLASSES[class_id]
        count = total_counts[class_id]
        print(f"  {class_name:<15}: {count:>5}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
