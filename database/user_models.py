from datetime import datetime

from flask_login import UserMixin

from .db import db, login_manager


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


class User(db.Model, UserMixin):
    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(120), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    age = db.Column(db.Integer, nullable=True)
    skin_type = db.Column(db.String(32), nullable=True)  # oily, dry, combination, sensitive
    role = db.Column(db.String(32), default="user")  # user / admin
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    predictions = db.relationship("Prediction", backref="user", lazy=True)
    routines = db.relationship("Routine", backref="user", lazy=True)
    appointments = db.relationship("Appointment", backref="user", lazy=True)

    def __repr__(self):
        return f"<User {self.email}>"


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    image_path = db.Column(db.String(255), nullable=False)
    acne_type = db.Column(db.String(120), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    severity = db.Column(db.Float, nullable=False)  # 0-100
    notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<Prediction {self.id} - User {self.user_id}>"


class Routine(db.Model):
    __tablename__ = "routines"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    acne_type = db.Column(db.String(120), nullable=False)
    age = db.Column(db.Integer, nullable=True)
    skin_type = db.Column(db.String(32), nullable=True)
    steps = db.Column(db.Text, nullable=False)  # JSON or newline separated text
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<Routine {self.id} - User {self.user_id}>"

