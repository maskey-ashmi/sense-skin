const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const emptyState = document.getElementById('scan-empty');
const startBtn = document.getElementById('start-camera');
const captureBtn = document.getElementById('capture');
const loadingEl = document.getElementById('scan-loading');
const shimmerEl = document.getElementById('scan-shimmer');
const resultSection = document.getElementById('result-section');
const resultPlaceholder = document.getElementById('result-placeholder');
const acneTypeEl = document.getElementById('acne-type');
const confidenceText = document.getElementById('confidence-text');
const lesionCountText = document.getElementById('lesion-count');
const rfPredictionEl = document.getElementById('rf-prediction');
const classScoresList = document.getElementById('class-scores');
const basicRoutineList = document.getElementById('basic-routine-list');
const advancedRoutineList = document.getElementById('advanced-routine-list');
const uploadInput = document.getElementById('upload-image');
const uploadBtn = document.getElementById('upload-analyze');

// Detection visualization elements
const detectionImage = document.getElementById('detection-image');
const detectionCanvas = document.getElementById('detection-canvas');
const detectionList = document.getElementById('detection-list');

let activeStream = null;
function setBusy(isBusy) {
  if (loadingEl) {
    loadingEl.classList.toggle('d-none', !isBusy);
  }
  if (shimmerEl) {
    shimmerEl.classList.toggle('d-none', !isBusy);
  }
  if (captureBtn) {
    captureBtn.disabled = isBusy || !activeStream;
  }
  if (startBtn) {
    startBtn.disabled = isBusy;
  }
  if (uploadBtn) {
    uploadBtn.disabled = isBusy || !uploadInput || !uploadInput.files || uploadInput.files.length === 0;
  }
}

function clearPreviewState() {
  if (emptyState) {
    emptyState.classList.remove('d-none');
  }
}

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert('Camera not supported in this browser.');
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    activeStream = stream;
    video.srcObject = stream;
    await video.play();
    video.classList.add('is-live');
    clearPreviewState();
    captureBtn.disabled = false;
  } catch (error) {
    console.error('Unable to access camera', error);
    alert('Could not access your camera.');
  }
}

function stopCameraPreview() {
  if (!activeStream) {
    return;
  }
  activeStream.getTracks().forEach((track) => track.stop());
  activeStream = null;
  if (video) {
    video.srcObject = null;
    video.classList.remove('is-live');
  }
  if (captureBtn) {
    captureBtn.disabled = true;
  }
}

function dataURLToBlob(dataUrl) {
  const [header, body] = dataUrl.split(',');
  const mimeMatch = header.match(/:(.*?);/);
  const mime = mimeMatch ? mimeMatch[1] : 'image/jpeg';
  const binary = atob(body);
  const bytes = new Uint8Array(binary.length);

  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }

  return new Blob([bytes], { type: mime });
}

function renderDetectionVisualization(data) {
  if (!detectionImage || !detectionCanvas || !detectionList) return;

  // Clear previous detections
  detectionList.innerHTML = '';

  // Draw bounding boxes
  const detections = data.detections || [];
  
  // Set the captured image
  if (data.image_path) {
    detectionImage.src = '/' + data.image_path;
    
    detectionImage.onload = function() {
      // Set canvas size to match displayed image size
      const rect = detectionImage.getBoundingClientRect();
      detectionCanvas.width = rect.width;
      detectionCanvas.height = rect.height;
      
      // Calculate scale factor
      const scaleX = detectionImage.naturalWidth / rect.width;
      const scaleY = detectionImage.naturalHeight / rect.height;
      
      const ctx = detectionCanvas.getContext('2d');
      ctx.clearRect(0, 0, detectionCanvas.width, detectionCanvas.height);
      
      // Draw each bounding box
      detections.forEach((detection, index) => {
        const [x1, y1, x2, y2] = detection.bbox;
        const type = detection.type;
        const confidence = detection.confidence;
        
        // Scale coordinates to displayed image size
        const scaledX1 = x1 / scaleX;
        const scaledY1 = y1 / scaleY;
        const scaledX2 = x2 / scaleX;
        const scaledY2 = y2 / scaleY;
        
        // Get color for this acne type
        const color = getDetectionColor(type);
        
        // Draw bounding box
        ctx.strokeStyle = color.border;
        ctx.lineWidth = 2;
        ctx.strokeRect(scaledX1, scaledY1, scaledX2 - scaledX1, scaledY2 - scaledY1);
        
        // Draw semi-transparent fill
        ctx.fillStyle = color.background;
        ctx.fillRect(scaledX1, scaledY1, scaledX2 - scaledX1, scaledY2 - scaledY1);
        
        // Draw label
        const labelText = `${type} (${(confidence * 100).toFixed(1)}%)`;
        ctx.fillStyle = color.border;
        const labelWidth = ctx.measureText(labelText).width + 4;
        ctx.fillRect(scaledX1, scaledY1 - 20, labelWidth, 20);
        ctx.fillStyle = 'white';
        ctx.font = '12px Arial';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText(labelText, scaledX1 + 2, scaledY1 - 18);
      });
    };

    // Create detection list
    detections.forEach((detection, index) => {
      const item = document.createElement('div');
      item.className = 'detection-item';
      
      const typeSpan = document.createElement('span');
      typeSpan.className = 'detection-type';
      typeSpan.textContent = detection.type;
      
      const confidenceSpan = document.createElement('span');
      confidenceSpan.className = 'detection-confidence';
      confidenceSpan.textContent = `${(detection.confidence * 100).toFixed(1)}%`;
      
      item.appendChild(typeSpan);
      item.appendChild(confidenceSpan);
      detectionList.appendChild(item);
    });
  } else {
    // No detections found
    const item = document.createElement('div');
    item.className = 'detection-item';
    item.innerHTML = '<span class="detection-type">No lesions detected</span>';
    detectionList.appendChild(item);
  }
}

function getDetectionColor(type) {
  const colors = {
    'Acne': { border: '#dc3545', background: 'rgba(220, 53, 69, 0.1)' },
    'unknown': { border: '#808080', background: 'rgba(128, 128, 128, 0.1)' }
  };
  return colors[type] || colors['unknown'];
}

function appendRoutineGroup(targetList, title, steps) {
  if (!targetList || !Array.isArray(steps) || steps.length === 0) {
    return;
  }

  const titleItem = document.createElement('li');
  titleItem.className = 'result-group-title';
  titleItem.textContent = title;
  targetList.appendChild(titleItem);

  steps.forEach((step) => {
    const item = document.createElement('li');
    item.textContent = step;
    targetList.appendChild(item);
  });
}

function renderResult(data) {
  acneTypeEl.textContent = data.primary_insight || data.acne_type || 'Unknown';

  // Confidence should match the primary insight.
  const primaryConfidence = Number(
    data.primary_confidence ?? data.confidence ?? 0
  );
  const displayConfidence = primaryConfidence > 1 ? primaryConfidence : primaryConfidence * 100;
  confidenceText.textContent = `${displayConfidence.toFixed(0)}%`;

  // Update lesion count
  if (lesionCountText) {
    lesionCountText.textContent = data.count || 0;
  }

  // Update Random Forest prediction
  if (rfPredictionEl && data.random_forest_prediction) {
    rfPredictionEl.textContent = data.random_forest_prediction;
  } else if (rfPredictionEl) {
    rfPredictionEl.textContent = 'Not available';
  }

  classScoresList.innerHTML = '';
  // Key insights for single class
  const classScores = data.class_scores || {};
  const yoloDisplayOrder = ['Acne'];
  yoloDisplayOrder.forEach((label) => {
    const score = Number(classScores[label] ?? 0);
    const item = document.createElement('span');
    const tone = score >= 55 ? 'attention' : 'healthy';
    item.className = `insight-tag ${tone}`;
    item.innerHTML = `<i class="bi bi-record-circle"></i><span>${label} ${score.toFixed(1)}%</span>`;
    classScoresList.appendChild(item);
  });

  // Render detection visualization
  renderDetectionVisualization(data);

  // Render Basic Routine
  basicRoutineList.innerHTML = '';
  if (data.basic_routine) {
    appendRoutineGroup(basicRoutineList, 'Morning', data.basic_routine.morning);
    appendRoutineGroup(basicRoutineList, 'Evening', data.basic_routine.evening);
    appendRoutineGroup(basicRoutineList, 'Weekly', data.basic_routine.weekly);
  }

  // Render Advanced Routine
  advancedRoutineList.innerHTML = '';
  if (data.advanced_routine) {
    appendRoutineGroup(advancedRoutineList, 'Morning', data.advanced_routine.morning);
    appendRoutineGroup(advancedRoutineList, 'Evening', data.advanced_routine.evening);
    appendRoutineGroup(advancedRoutineList, 'Weekly', data.advanced_routine.weekly);
  }

  resultPlaceholder.classList.add('d-none');
  resultSection.classList.remove('d-none');
}

async function sendImage(fileOrBlob, filename) {
  const formData = new FormData();
  formData.append('image', fileOrBlob, filename);

  setBusy(true);
  resultSection.classList.add('d-none');
  resultPlaceholder.classList.remove('d-none');

  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      body: formData,
      credentials: 'same-origin', // Include cookies for session
      headers: {
        'X-Requested-With': 'XMLHttpRequest' // Mark as AJAX request
      }
    });
    
    // Handle redirects (session expiry)
    if (response.redirected) {
      window.location.href = response.url;
      return;
    }
    
    const contentType = response.headers.get('content-type') || '';
    const payload = contentType.includes('application/json')
      ? await response.json()
      : { error: 'Invalid response from server.' };

    if (!response.ok) {
      if (response.status === 401) {
        // Session expired - redirect to login
        window.location.href = '/login';
        return;
      }
      alert(payload.error || 'Prediction failed.');
      return;
    }

    renderResult(payload);
  } catch (error) {
    console.error(error);
    alert('Something went wrong while analyzing the image.');
  } finally {
    setBusy(false);
  }
}

async function captureAndSend() {
  if (!activeStream || !video.videoWidth || !video.videoHeight) {
    alert('Camera is not ready yet.');
    return;
  }

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const context = canvas.getContext('2d');
  context.drawImage(video, 0, 0, canvas.width, canvas.height);

  const blob = dataURLToBlob(canvas.toDataURL('image/jpeg'));
  await sendImage(blob, 'capture.jpg');
}

async function uploadAndSend() {
  if (!uploadInput || !uploadInput.files || uploadInput.files.length === 0) {
    alert('Please choose an image first.');
    return;
  }

  const file = uploadInput.files[0];
  await sendImage(file, file.name || 'upload.jpg');
}

if (startBtn) {
  startBtn.addEventListener('click', (event) => {
    event.preventDefault();
    startCamera();
  });
}

if (captureBtn) {
  captureBtn.addEventListener('click', (event) => {
    event.preventDefault();
    captureAndSend();
  });
}

if (uploadInput) {
  uploadInput.addEventListener('change', () => {
    if (uploadBtn) {
      uploadBtn.disabled = !uploadInput.files || uploadInput.files.length === 0;
    }
  });
}

if (uploadBtn) {
  uploadBtn.addEventListener('click', (event) => {
    event.preventDefault();
    uploadAndSend();
  });
}

window.addEventListener('beforeunload', stopCameraPreview);

