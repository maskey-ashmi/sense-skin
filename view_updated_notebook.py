
import json

with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("--- CELLS 7-20 (relevant code) ---")
for i in range(7, 20):
    if nb['cells'][i]['cell_type'] == 'code':
        print(f"\n--- CELL {i} ---")
        print(''.join(nb['cells'][i]['source']))
