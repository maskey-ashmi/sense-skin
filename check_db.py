import os
from flask import Flask
from database.db import db
from database.user_models import User
# If your Doctor model is inside doctor_models.py, we import it to avoid the relationship error
try:
    from database.doctor_models import Doctor 
except ImportError:
    Doctor = None

app = Flask(__name__)

# Direct path to your database file
db_path = os.path.join(os.getcwd(), 'skin_analysis.db') 
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{db_path}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

with app.app_context():
    try:
        print(f"\n--- DATABASE: {db_path} ---")
        
        # 1. Check Users
        print("\n--- TABLE: User ---")
        users = User.query.all()
        if not users:
            print("No users found.")
        for u in users:
            role = getattr(u, 'role', 'N/A')
            is_admin = getattr(u, 'is_admin', 'N/A')
            print(f"ID: {u.id} | Email: {u.email} | Role: {role} | Admin: {is_admin}")
        
        # 2. Check Doctors (if the table exists)
        if Doctor:
            print("\n--- TABLE: Doctor ---")
            doctors = Doctor.query.all()
            if not doctors:
                print("No doctors found.")
            for d in doctors:
                print(f"ID: {d.id} | Email: {d.email} | Specialty: {getattr(d, 'specialty', 'N/A')}")
                
    except Exception as e:
        print(f"\nError: {e}")