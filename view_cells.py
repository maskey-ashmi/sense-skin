
import json

with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("--- CODE CELLS CONTENTS ---")
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        print(f"\n=== CELL {i} ===")
        print(''.join(cell['source']))
