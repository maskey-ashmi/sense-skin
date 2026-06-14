
import json

# Load notebook
with open('acne-classification-using-cnn.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Find cell that sets base_dir
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'code':
        source = ''.join(cell['source'])
        if 'base_dir' in source:
            print(f"Found base_dir in cell {i}")
            # Replace the path
            new_source = source.replace(
                r'/kaggle/input/acne-dataset-image/AcneDataset',
                r'C:\Users\Ashmi\.cache\kagglehub\datasets\tiswan14\acne-dataset-image\versions\1\AcneDataset'
            )
            cell['source'] = [line + '\n' for line in new_source.strip().split('\n')]
            cell['outputs'] = []
            cell['execution_count'] = None
            break

# Save updated notebook
with open('acne-classification-using-cnn.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook paths updated successfully!")
