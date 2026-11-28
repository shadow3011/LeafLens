/**
 * LeafLens — API service layer
 * All communication with the Flask backend goes through this file.
 * Backend base URL is configurable via VITE_API_BASE env var.
 */

const API_BASE = import.meta.env.VITE_API_BASE || '';
/**
 * Check backend health and model status.
 * @returns {Promise<object>} health response JSON
 */
export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
  return res.json();
}

/**
 * Send an image for CNN classification.
 * @param {File} imageFile  - The image File object from the upload input
 * @returns {Promise<object>} prediction response
 */
export async function predictImage(imageFile) {
  const form = new FormData();
  form.append('image', imageFile);

  const res = await fetch(`${API_BASE}/api/predict`, {
    method: 'POST',
    body: form,
  });

  const data = await res.json();
  if (!res.ok) {
    // Propagate backend error message to the UI
    throw new Error(data.message || `Prediction failed: ${res.status}`);
  }
  return data;
}

/**
 * Apply an image-processing operation on the server.
 * @param {File}   imageFile  - The image File object
 * @param {string} operation  - 'grayscale' | 'hsv' | 'gaussian_blur' | 'sharpen'
 * @returns {Promise<object>} { operation, image (base64 PNG), description }
 */
export async function processImage(imageFile, operation) {
  const form = new FormData();
  form.append('image', imageFile);
  form.append('operation', operation);

  const res = await fetch(`${API_BASE}/api/process`, {
    method: 'POST',
    body: form,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.message || `Processing failed: ${res.status}`);
  }
  return data;
}

/**
 * Fetch training history and test metrics.
 * @returns {Promise<object>}
 */
export async function fetchTrainingData() {
  const res = await fetch(`${API_BASE}/api/training-data`);
  if (!res.ok) throw new Error(`Could not fetch training data: ${res.status}`);
  return res.json();
}

/**
 * Fetch a training plot image as base64.
 * @param {'training_curves'|'confusion_matrix'} plotName
 * @returns {Promise<string>} base64 PNG string
 */
export async function fetchPlot(plotName) {
  const res = await fetch(`${API_BASE}/api/plot/${plotName}`);
  const data = await res.json();
  if (!res.ok) throw new Error(data.message || `Plot '${plotName}' not found`);
  return data.image; // base64 string
}
