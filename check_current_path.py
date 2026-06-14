
import json

with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if 'base_dir' in source:
            print(f"\nCell {i}:")
            print(source)
