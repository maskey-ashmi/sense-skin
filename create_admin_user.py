
#!/usr/bin/env python3
"""
Script to create an admin user for the web application
"""

import os
from app import app
from database.db import db, bcrypt
from database.user_models import User


def create_admin():
    print("="*60)
    print("CREATE ADMIN USER")
    print("="*60)

    with app.app_context():
        # Check if admin already exists
        existing_admin = User.query.filter_by(role="admin").first()
        if existing_admin:
            print("\nAdmin user already exists!")
            print(f"Email: {existing_admin.email}")
            print(f"Name: {existing_admin.name}")
            return

        # Default admin credentials
        admin_email = "admin@example.com"
        admin_password = "admin123"
        admin_name = "Admin User"

        print(f"\nCreating admin user...")
        print(f"Email: {admin_email}")
        print(f"Password: {admin_password}")
        print(f"Name: {admin_name}")

        # Create admin user
        pw_hash = bcrypt.generate_password_hash(admin_password).decode("utf-8")
        admin_user = User(
            name=admin_name,
            email=admin_email,
            password_hash=pw_hash,
            age=30,
            skin_type="combination",
            role="admin"
        )

        db.session.add(admin_user)
        db.session.commit()

        print("\n✅ Admin user created successfully!")
        print("\nYou can now log in with:")
        print(f"  Email: {admin_email}")
        print(f"  Password: {admin_password}")
        print("\nIMPORTANT: Change the password after first login!")


if __name__ == "__main__":
    create_admin()
