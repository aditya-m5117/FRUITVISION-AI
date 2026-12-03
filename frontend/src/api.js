const API_BASE = import.meta.env.VITE_API_BASE || '';

async function handleResponse(res) {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed with status ${res.status}`);
  }
  return data;
}

export async function fetchModelsStatus() {
  const res = await fetch(`${API_BASE}/api/models/status`);
  return handleResponse(res);
}

export async function detectImage({ file, modelType, confidenceThreshold }) {
  const form = new FormData();
  form.append('file', file);
  form.append('model_type', modelType);
  form.append('confidence_threshold', String(confidenceThreshold));

  const res = await fetch(`${API_BASE}/api/detect/image`, {
    method: 'POST',
    body: form,
  });
  return handleResponse(res);
}

export async function startVideoDetection({
  file,
  modelType,
  confidenceThreshold,
  frameInterval,
}) {
  const form = new FormData();
  form.append('file', file);
  form.append('model_type', modelType);
  form.append('confidence_threshold', String(confidenceThreshold));
  form.append('frame_interval', String(frameInterval));

  const res = await fetch(`${API_BASE}/api/detect/video`, {
    method: 'POST',
    body: form,
  });
  return handleResponse(res);
}

export async function fetchVideoJobStatus(jobId) {
  const res = await fetch(`${API_BASE}/api/detect/video/${jobId}`);
  return handleResponse(res);
}

export async function stopVideoDetection(jobId) {
  const res = await fetch(`${API_BASE}/api/detect/video/${jobId}/stop`, {
    method: 'POST',
  });
  return handleResponse(res);
}

export async function detectCameraFrame({
  blob,
  modelType,
  confidenceThreshold,
  recordHistory,
}) {
  const form = new FormData();
  form.append('file', blob, 'frame.jpg');
  form.append('model_type', modelType);
  form.append('confidence_threshold', String(confidenceThreshold));
  form.append('record_history', recordHistory ? 'true' : 'false');

  const res = await fetch(`${API_BASE}/api/detect/camera`, {
    method: 'POST',
    body: form,
  });
  return handleResponse(res);
}

export async function fetchAnalytics() {
  const res = await fetch(`${API_BASE}/api/analytics`);
  return handleResponse(res);
}

export async function clearHistory() {
  const res = await fetch(`${API_BASE}/api/history`, { method: 'DELETE' });
  return handleResponse(res);
}

export function resolveMediaUrl(path) {
  if (!path) return '';
  if (path.startsWith('http') || path.startsWith('data:')) return path;
  return `${API_BASE}${path}`;
}
