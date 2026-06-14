document.addEventListener('DOMContentLoaded', async () => {
  try {
    const session = await window.loadAppSession();
    const user = session.user || {};
    const profileReady = Boolean(user.age) && Boolean(user.skin_type);

    document.getElementById('scan-profile-name').textContent = user.name || 'Skin profile';

    const ageLabel = user.age ?? 'N/A';
    const skinTypeLabel = user.skin_type ? user.skin_type[0].toUpperCase() + user.skin_type.slice(1) : 'Not set';
    document.getElementById('scan-profile-meta').textContent = `Age ${ageLabel} • ${skinTypeLabel}`;

    document.getElementById('scan-profile-alert').classList.toggle('d-none', profileReady);
    document.getElementById('start-camera').disabled = !profileReady;

    const uploadButton = document.getElementById('upload-analyze');
    if (uploadButton) {
      uploadButton.disabled = !profileReady;
    }
  } catch (error) {
    console.error(error);
  }
});
