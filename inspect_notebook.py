
import json

# Load and inspect the notebook structure
with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("Notebook keys:", list(nb.keys()))
print("\nNumber of cells:", len(nb['cells']))
print("\n--- Cell types ---")
for i, cell in enumerate(nb['cells']):
    print(f"Cell {i}: {cell['cell_type']}")
