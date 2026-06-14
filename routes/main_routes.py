import os
from datetime import datetime

from flask import current_app, flash, redirect, request, url_for
from flask_login import login_required, current_user

from database.db import db
from database.doctor_models import Appointment, Doctor
from database.user_models import Prediction
from .page_utils import format_local_datetime, page_response_payload, serve_page
from . import main_bp


def _remove_prediction_image_if_unused(image_path: str) -> None:
    image_file_path = os.path.join(current_app.root_path, image_path)
    image_still_used = Prediction.query.filter_by(image_path=image_path).first() is not None

    if not image_still_used and os.path.exists(image_file_path):
        os.remove(image_file_path)


@main_bp.route("/")
def index():
    return serve_page("pages/index.html")


@main_bp.route("/dashboard")
@login_required
def dashboard():
    return serve_page("pages/dashboard/user_dashboard.html")


@main_bp.route("/scan")
@login_required
def scan():
    return serve_page("pages/scan.html")


@main_bp.route("/book-appointment")
def book_appointment():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard", _anchor="book-appointment"))
    return redirect(url_for("auth.login", next=url_for("main.dashboard", _anchor="book-appointment")))


@main_bp.route("/appointments", methods=["POST"])
@login_required
def create_appointment():
    doctor_id = request.form.get("doctor_id", type=int)
    appointment_date = request.form.get("appointment_date", type=str)
    appointment_time = request.form.get("appointment_time", type=str)

    if not doctor_id or not appointment_date or not appointment_time:
        flash("Please select a doctor, date, and time.", "warning")
        return redirect(url_for("main.dashboard"))

    doctor = Doctor.query.get(doctor_id)
    if doctor is None:
        flash("Selected doctor was not found.", "danger")
        return redirect(url_for("main.dashboard"))

    try:
        appointment_at = datetime.strptime(
            f"{appointment_date} {appointment_time}",
            "%Y-%m-%d %H:%M",
        )
    except ValueError:
        flash("Invalid appointment date or time.", "danger")
        return redirect(url_for("main.dashboard"))

    # Check if appointment date/time is in the past
    now = datetime.utcnow()
    if appointment_at < now:
        flash("Cannot book an appointment in the past. Please select a future date and time.", "danger")
        return redirect(url_for("main.dashboard"))

    appointment = Appointment(
        user_id=current_user.id,
        doctor_id=doctor.id,
        appointment_time=appointment_at,
        status="successful",
    )
    db.session.add(appointment)
    db.session.commit()

    flash(
        f"Appointment booked successfully with {doctor.name} on {appointment_at.strftime('%d %b %Y at %I:%M %p')}.",
        "success",
    )
    return redirect(url_for("main.dashboard"))


@main_bp.route("/predictions/<int:prediction_id>/delete", methods=["POST"])
@login_required
def delete_prediction(prediction_id: int):
    prediction = Prediction.query.get_or_404(prediction_id)

    if current_user.role != "admin" and prediction.user_id != current_user.id:
        flash("You are not allowed to delete this photo.", "danger")
        return redirect(url_for("main.dashboard"))

    image_path = prediction.image_path

    db.session.delete(prediction)
    db.session.commit()

    _remove_prediction_image_if_unused(image_path)

    flash("Photo deleted successfully.", "success")
    if current_user.role == "admin":
        return redirect(url_for("admin.admin_dashboard"))
    return redirect(url_for("main.dashboard"))


@main_bp.route("/predictions/bulk-delete", methods=["POST"])
@login_required
def bulk_delete_predictions():
    prediction_ids = request.form.getlist("prediction_ids", type=int)
    if not prediction_ids:
        flash("Select at least one photo to delete.", "warning")
        return redirect(url_for("main.dashboard"))

    predictions = Prediction.query.filter(Prediction.id.in_(prediction_ids)).all()
    allowed_predictions = [
        prediction
        for prediction in predictions
        if current_user.role == "admin" or prediction.user_id == current_user.id
    ]

    if not allowed_predictions:
        flash("You are not allowed to delete the selected photos.", "danger")
        return redirect(url_for("main.dashboard"))

    deleted_count = 0
    image_paths = {prediction.image_path for prediction in allowed_predictions}
    for prediction in allowed_predictions:
        db.session.delete(prediction)
        deleted_count += 1

    db.session.commit()

    for image_path in image_paths:
        _remove_prediction_image_if_unused(image_path)

    noun = "photo" if deleted_count == 1 else "photos"
    flash(f"{deleted_count} {noun} deleted successfully.", "success")
    return redirect(url_for("main.dashboard"))


@main_bp.route("/api/dashboard")
@login_required
def dashboard_data():
    latest_prediction = (
        Prediction.query.filter_by(user_id=current_user.id)
        .order_by(Prediction.created_at.desc())
        .first()
    )
    predictions = (
        Prediction.query.filter_by(user_id=current_user.id)
        .order_by(Prediction.created_at.asc())
        .all()
    )
    appointments = (
        Appointment.query.filter_by(user_id=current_user.id)
        .join(Doctor)
        .order_by(Appointment.appointment_time.desc())
        .all()
    )
    doctors = Doctor.query.order_by(Doctor.rating.desc(), Doctor.name.asc()).all()

    chart_labels = []
    chart_values = []

    history_entries = [
        {
            "day_label": f"Day {index}",
            "prediction": {
                "id": prediction.id,
                "image_path": prediction.image_path.replace("\\", "/"),
                "acne_type": prediction.acne_type,
                "confidence": round(prediction.confidence, 4),
                "created_at": prediction.created_at.isoformat() if prediction.created_at else None,
                "created_at_display": format_local_datetime(prediction.created_at),
            },
        }
        for index, prediction in enumerate(predictions, start=1)
    ]

    next_appointment = next(
        (appointment for appointment in appointments if appointment.appointment_time >= datetime.utcnow()),
        appointments[0] if appointments else None,
    )

    appointment_payload = [
        {
            "id": appointment.id,
            "doctor": {
                "id": appointment.doctor.id,
                "name": appointment.doctor.name,
                "specialization": appointment.doctor.specialization,
            },
            "status": appointment.status,
            "appointment_time": appointment.appointment_time.isoformat(),
            "appointment_time_display": format_local_datetime(appointment.appointment_time),
        }
        for appointment in appointments
    ]
    doctor_payload = [
        {
            "id": doctor.id,
            "name": doctor.name,
            "specialization": doctor.specialization,
            "location": doctor.location,
            "experience_years": doctor.experience_years,
            "rating": doctor.rating,
        }
        for doctor in doctors
    ]

    next_appointment_payload = None
    if next_appointment is not None:
        next_appointment_payload = {
            "id": next_appointment.id,
            "doctor": {
                "id": next_appointment.doctor.id,
                "name": next_appointment.doctor.name,
                "specialization": next_appointment.doctor.specialization,
            },
            "status": next_appointment.status,
            "appointment_time": next_appointment.appointment_time.isoformat(),
            "appointment_time_display": format_local_datetime(next_appointment.appointment_time),
        }

    latest_prediction_payload = None
    if latest_prediction is not None:
        latest_prediction_payload = {
            "id": latest_prediction.id,
            "acne_type": latest_prediction.acne_type,
            "confidence": round(latest_prediction.confidence, 4),
        }

    profile_ready = current_user.age is not None and bool(current_user.skin_type)

    return page_response_payload(
        current_user,
        profile_ready=profile_ready,
        latest_prediction=latest_prediction_payload,
        history_entries=history_entries,
        appointments=appointment_payload,
        doctors=doctor_payload,
        next_appointment=next_appointment_payload,
        chart_labels=chart_labels,
        chart_values=chart_values,
    )

