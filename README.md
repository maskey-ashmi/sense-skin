# SkinSense (Flask + YOLOv5) - Run Guide

## 1) Create a virtual environment

PowerShell (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Configure MySQL (required)

This app uses MySQL by default (see `config.py`).

Environment variables (optional overrides):

- `DB_USER` (default: `root`)
- `DB_PASSWORD` (default: `root`)
- `DB_HOST` (default: `localhost`)
- `DB_PORT` (default: `3306`)
- `DB_NAME` (default: `skin_analysis`)
- `SECRET_KEY` (recommended)

Create the database (does not create tables; tables are created on app start):

```powershell
python setup_mysql_database.py
```

## 3) Start the Flask app

```powershell
python app.py
```

Then open:

- `http://127.0.0.1:5000/`

## 4) Default seeded users

On first start, the app seeds:

- Default doctors
- An admin user (if no admin exists):
  - Email: `ADMIN_EMAIL` (default `admin@skinsense.ai`)
  - Password: `ADMIN_PASSWORD` (default `admin123`)

Example override:

```powershell
$env:ADMIN_EMAIL="admin@example.com"
$env:ADMIN_PASSWORD="change-me"
python app.py
```

## Notes

- YOLO weights are expected under `models/` (for example `models/best1.pt`, `models/best4.pt`).
- If you do not have a GPU, PyTorch will run on CPU (slower).
