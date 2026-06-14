document.addEventListener('DOMContentLoaded', async () => {
  try {
    const response = await fetch('/api/admin/dashboard', {
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      if (response.redirected) {
        window.location.href = response.url;
      }
      throw new Error('Unable to load admin dashboard.');
    }

    const payload = await response.json();
    const unauthorized = document.getElementById('admin-unauthorized');
    const content = document.getElementById('admin-content');

    if (payload.unauthorized) {
      unauthorized.classList.remove('d-none');
      content.classList.add('d-none');
      return;
    }

    unauthorized.classList.add('d-none');
    content.classList.remove('d-none');
    document.getElementById('admin-users-count').textContent = payload.users_count ?? 0;
    document.getElementById('admin-scans-count').textContent = payload.scans_count ?? 0;
    document.getElementById('admin-doctors-count').textContent = Array.isArray(payload.doctors) ? payload.doctors.length : 0;

    document.getElementById('admin-users-list').innerHTML = (payload.users || [])
      .map(
        (user) => `
          <div class="appointment-card">
            <div>
              <h3>${window.escapeHtml(user.name)}</h3>
              <p class="mb-1">${window.escapeHtml(user.email)}</p>
              <small>${window.escapeHtml(user.role)} • ${window.escapeHtml(user.skin_type || 'Not set')}</small>
            </div>
            <span class="status-badge${user.role === 'admin' ? ' success' : ''}">${window.escapeHtml(user.role)}</span>
          </div>
        `
      )
      .join('');

    const appointments = payload.appointments || [];
    document.getElementById('admin-appointments-list').innerHTML = appointments.length
      ? appointments
          .map(
            (appointment) => `
              <div class="appointment-card">
                <div>
                  <h3>${window.escapeHtml(appointment.doctor.name)}</h3>
                  <p class="mb-1">User #${appointment.user_id}</p>
                  <small>${window.escapeHtml(appointment.appointment_time_display)}</small>
                </div>
                <span class="status-badge success">${window.escapeHtml(appointment.status)}</span>
              </div>
            `
          )
          .join('')
      : `
          <div class="empty-state editorial-soft">
            <i class="bi bi-calendar2-heart"></i>
            <p>No appointments yet.</p>
          </div>
        `;

    const predictions = payload.predictions || [];
    document.getElementById('admin-predictions-list').innerHTML = predictions.length
      ? predictions
          .map(
            (prediction) => `
              <article class="history-card">
                <div class="history-image-wrap">
                  <img src="/${window.escapeHtml(prediction.image_path)}" alt="Uploaded scan" class="history-image" />
                </div>
                <div class="history-copy">
                  <div class="history-topline">
                    <span class="history-day">User #${prediction.user_id}</span>
                    <span class="status-badge">${window.escapeHtml(prediction.acne_type)}</span>
                  </div>
                  <p class="history-meta mb-2">Confidence ${(Number(prediction.confidence || 0) * 100).toFixed(1)}%</p>
                  <small class="text-muted">${window.escapeHtml(prediction.created_at_display || '')}</small>
                  <div class="d-flex flex-wrap gap-2 mt-3">
                    <a href="/${window.escapeHtml(prediction.image_path)}" target="_blank" class="btn btn-outline-editorial btn-sm">View Photo</a>
                    <form method="POST" action="/predictions/${prediction.id}/delete">
                      <button type="submit" class="btn btn-outline-editorial danger-tone btn-sm">Delete Photo</button>
                    </form>
                  </div>
                </div>
              </article>
            `
          )
          .join('')
      : `
          <div class="empty-state editorial-soft">
            <i class="bi bi-images"></i>
            <p>No uploaded photos yet.</p>
          </div>
        `;
  } catch (error) {
    console.error(error);
  }
});
