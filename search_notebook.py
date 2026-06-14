
import json

with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

print("--- SEARCHING ALL CODE CELLS FOR PATH REFERENCES ---")
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if any(keyword in source for keyword in ['base_dir', 'skin_project', 'AcneDataset']):
            print(f"\n--- CELL {i} ---")
            print(source)
