from flask_login import login_required, current_user

from database.doctor_models import Appointment, Doctor
from database.user_models import Prediction, User
from . import admin_bp
from .page_utils import format_local_datetime, page_response_payload, serve_page


@admin_bp.route("/admin")
@login_required
def admin_dashboard():
    return serve_page("pages/dashboard/admin_dashboard.html")


@admin_bp.route("/api/admin/dashboard")
@login_required
def admin_dashboard_data():
    if current_user.role != "admin":
        return page_response_payload(current_user, unauthorized=True)

    users_count = User.query.count()
    scans_count = Prediction.query.count()
    doctors = Doctor.query.all()
    appointments = Appointment.query.order_by(Appointment.appointment_time.desc()).limit(10).all()
    predictions = (
        Prediction.query.order_by(Prediction.created_at.desc())
        .limit(12)
        .all()
    )
    users = User.query.order_by(User.created_at.desc()).limit(10).all()

    return page_response_payload(
        current_user,
        unauthorized=False,
        users_count=users_count,
        scans_count=scans_count,
        doctors=[
            {
                "id": doctor.id,
                "name": doctor.name,
                "specialization": doctor.specialization,
            }
            for doctor in doctors
        ],
        appointments=[
            {
                "id": appointment.id,
                "user_id": appointment.user_id,
                "status": appointment.status,
                "doctor": {
                    "id": appointment.doctor.id,
                    "name": appointment.doctor.name,
                },
                "appointment_time": appointment.appointment_time.isoformat(),
                "appointment_time_display": format_local_datetime(appointment.appointment_time),
            }
            for appointment in appointments
        ],
        predictions=[
            {
                "id": prediction.id,
                "user_id": prediction.user_id,
                "image_path": prediction.image_path.replace("\\", "/"),
                "acne_type": prediction.acne_type,
                "confidence": round(prediction.confidence, 4),
                "created_at": prediction.created_at.isoformat() if prediction.created_at else None,
                "created_at_display": format_local_datetime(prediction.created_at),
            }
            for prediction in predictions
        ],
        users=[
            {
                "id": user.id,
                "name": user.name,
                "email": user.email,
                "role": user.role,
                "skin_type": user.skin_type,
            }
            for user in users
        ],
    )

