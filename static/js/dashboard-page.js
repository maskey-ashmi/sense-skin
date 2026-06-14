function renderHistory(entries) {
  const container = document.getElementById('history-content');
  if (!Array.isArray(entries) || entries.length === 0) {
    container.innerHTML = `
      <div class="empty-state editorial-soft">
        <i class="bi bi-images"></i>
        <p>No scan history yet. Start with your first analysis and your images will live here.</p>
      </div>
    `;
    return;
  }

  container.innerHTML = `
    <button class="btn btn-outline-editorial mb-3" type="button" data-bs-toggle="collapse" data-bs-target="#historyPanel" aria-expanded="true" aria-controls="historyPanel">
      Show History
    </button>
    <div id="historyPanel" class="collapse show">
      <form id="bulkDeleteForm" method="POST" action="/predictions/bulk-delete"></form>
      <div class="history-toolbar mb-3">
        <label for="historySelectAll" class="history-select-all">
          <input id="historySelectAll" type="checkbox" />
          <span>Select all photos</span>
        </label>
        <button id="bulkDeleteButton" type="submit" form="bulkDeleteForm" class="btn btn-outline-editorial danger-tone" disabled>
          Delete Selected
        </button>
      </div>
      <div class="history-grid">
        ${entries
          .map(({ day_label: dayLabel, prediction }) => {
            const imagePath = `/${window.escapeHtml(prediction.image_path)}`;
            return `
              <article class="history-card">
                <div class="history-image-wrap">
                  <img src="${imagePath}" alt="${window.escapeHtml(dayLabel)} scan image" class="history-image" />
                </div>
                <div class="history-copy">
                  <label class="history-select-row mb-3">
                    <input class="history-select-checkbox" type="checkbox" name="prediction_ids" value="${prediction.id}" form="bulkDeleteForm" />
                    <span>Select this photo</span>
                  </label>
                  <div class="history-topline">
                    <span class="history-day">${window.escapeHtml(dayLabel)}</span>
                    <span class="status-badge">${window.escapeHtml(prediction.acne_type)}</span>
                  </div>
                  <p class="history-meta mb-2">Confidence ${(Number(prediction.confidence || 0) * 100).toFixed(1)}%</p>
                  <small class="text-muted">${window.escapeHtml(prediction.created_at_display || '')}</small>
                  <div class="d-flex flex-wrap gap-2 mt-3">
                    <a href="${imagePath}" target="_blank" class="btn btn-outline-editorial btn-sm">View Photo</a>
                    <form method="POST" action="/predictions/${prediction.id}/delete">
                      <button type="submit" class="btn btn-outline-editorial danger-tone btn-sm">Delete Photo</button>
                    </form>
                  </div>
                </div>
              </article>
            `;
          })
          .join('')}
      </div>
    </div>
  `;

  const selectAll = document.getElementById('historySelectAll');
  const checkboxes = Array.from(document.querySelectorAll('.history-select-checkbox'));
  const bulkDeleteButton = document.getElementById('bulkDeleteButton');

  const syncState = () => {
    const checkedCount = checkboxes.filter((checkbox) => checkbox.checked).length;
    bulkDeleteButton.disabled = checkedCount === 0;
    selectAll.checked = checkedCount === checkboxes.length;
    selectAll.indeterminate = checkedCount > 0 && checkedCount < checkboxes.length;
  };

  selectAll.addEventListener('change', () => {
    checkboxes.forEach((checkbox) => {
      checkbox.checked = selectAll.checked;
    });
    syncState();
  });
  checkboxes.forEach((checkbox) => checkbox.addEventListener('change', syncState));
  syncState();
}

function renderAppointments(appointments) {
  const container = document.getElementById('appointments-content');
  if (!Array.isArray(appointments) || appointments.length === 0) {
    container.innerHTML = `
      <div class="empty-state editorial-soft">
        <i class="bi bi-calendar2-heart"></i>
        <p>No doctor appointments yet. Use the booking card to add one.</p>
      </div>
    `;
    return;
  }

  container.innerHTML = `
    <div class="appointment-list">
      ${appointments
        .map(
          (appointment) => `
            <div class="appointment-card">
              <div>
                <h3>${window.escapeHtml(appointment.doctor.name)}</h3>
                <p class="mb-1">${window.escapeHtml(appointment.doctor.specialization)}</p>
                <small>${window.escapeHtml(appointment.appointment_time_display)}</small>
              </div>
              <span class="status-badge success">${window.escapeHtml(appointment.status)}</span>
            </div>
          `
        )
        .join('')}
    </div>
  `;
}

document.addEventListener('DOMContentLoaded', async () => {
  try {
    const response = await fetch('/api/dashboard', {
      headers: { Accept: 'application/json' },
    });
    if (!response.ok) {
      if (response.redirected) {
        window.location.href = response.url;
      }
      throw new Error('Unable to load dashboard.');
    }

    const payload = await response.json();
    const latest = payload.latest_prediction;
    const nextAppointment = payload.next_appointment;

    document.getElementById('latest-condition').textContent = latest?.acne_type || 'No scan yet';

    if (nextAppointment) {
      document.getElementById('upcoming-appointment-title').textContent = nextAppointment.doctor.name;
      document.getElementById('upcoming-appointment-meta').textContent = nextAppointment.appointment_time_display;
      const status = document.getElementById('upcoming-appointment-status');
      status.textContent = nextAppointment.status;
      status.classList.remove('d-none');
    }

    const doctorSelect = document.getElementById('doctor_id');
    (payload.doctors || []).forEach((doctor) => {
      const option = document.createElement('option');
      option.value = doctor.id;
      option.textContent = `${doctor.name} - ${doctor.specialization}`;
      doctorSelect.appendChild(option);
    });

    renderHistory(payload.history_entries || []);
    renderAppointments(payload.appointments || []);
  } catch (error) {
    console.error(error);
  }
});
