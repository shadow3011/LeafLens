/**
 * LeafLens — App.jsx
 * Root component. Assembles the full UI:
 *   1. Hero header with server health status
 *   2. Upload + image processing panel
 *   3. CNN prediction results panel
 *   4. Training history & evaluation section
 *   5. Educational disclaimer footer
 *
 * All real data comes from the Flask backend via ./api.js.
 * No results are fabricated.
 */

import { useState, useEffect, useCallback, useRef } from 'react';
import './App.css';
import {
  fetchHealth,
  predictImage,
  processImage,
  fetchTrainingData,
  fetchPlot,
} from './api.js';

// Frontend presentation scope only. This does NOT change model outputs or predictions.
const DISPLAY_FOCUS_CLASSES = new Set([
  'Pepper__bell___Bacterial_spot',
  'Pepper__bell___healthy',
  'Tomato_healthy',
]);

// ── Processing operations metadata ──────────────────────────
const OPERATIONS = [
  {
    id: 'grayscale',
    icon: '◑',
    name: 'Grayscale',
    desc: 'Luminance conversion',
  },
  {
    id: 'hsv',
    icon: '🌈',
    name: 'HSV',
    desc: 'Hue–Saturation–Value',
  },
  {
    id: 'gaussian_blur',
    icon: '🔵',
    name: 'Gaussian Blur',
    desc: 'Noise reduction',
  },
  {
    id: 'sharpen',
    icon: '⬡',
    name: 'Sharpen',
    desc: 'Edge enhancement',
  },
];

// ── Small reusable sub-components ────────────────────────────

function Alert({ type = 'info', icon, children }) {
  const icons = { error: '⚠', warning: '⚡', info: 'ℹ', success: '✓' };
  return (
    <div className={`alert alert-${type}`} role="alert">
      <span className="alert-icon">{icon || icons[type]}</span>
      <span>{children}</span>
    </div>
  );
}

function Spinner({ label = 'Loading…' }) {
  return (
    <div className="loading-overlay">
      <div className="spinner" aria-label="Loading" />
      <span className="text-muted">{label}</span>
    </div>
  );
}

function SectionHeading({ icon, title }) {
  return (
    <div className="section-heading">
      <span className="heading-icon">{icon}</span>
      <h2>{title}</h2>
    </div>
  );
}

function ConfBar({ value, isTop }) {
  // value is 0–1
  const pct = Math.round(value * 100);
  return (
    <div className="conf-bar-track" role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
      <div
        className={`conf-bar-fill${isTop ? ' is-top' : ''}`}
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}

// ── Upload zone ──────────────────────────────────────────────

function UploadZone({ onFileSelect, hasFile }) {
  const [dragOver, setDragOver] = useState(false);
  const inputRef = useRef(null);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) onFileSelect(file);
  }, [onFileSelect]);

  const handleChange = (e) => {
    const file = e.target.files?.[0];
    if (file) onFileSelect(file);
  };

  return (
    <div
      id="upload-zone"
      className={`upload-zone${dragOver ? ' drag-over' : ''}`}
      onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
      onClick={() => inputRef.current?.click()}
      role="button"
      tabIndex={0}
      aria-label="Upload leaf image"
      onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click(); }}
    >
      <input
        ref={inputRef}
        type="file"
        id="file-input"
        accept="image/jpeg,image/png,image/bmp,image/webp,image/tiff"
        onChange={handleChange}
        style={{ display: 'none' }}
        aria-hidden="true"
      />
      <span className="upload-icon">{hasFile ? '🔄' : '🌿'}</span>
      <p style={{ fontWeight: 600, color: 'var(--color-text-primary)' }}>
        {hasFile ? 'Upload a different image' : 'Drop a leaf image here'}
      </p>
      <p style={{ fontSize: '0.85rem' }}>or click to browse</p>
      <p className="upload-hint">JPG, PNG, BMP, WebP · max 10 MB</p>
    </div>
  );
}

// ── Image tile ───────────────────────────────────────────────

function ImageTile({ src, label, isBase64 = true }) {
  if (!src) return null;
  const imgSrc = isBase64 ? `data:image/png;base64,${src}` : src;
  return (
    <div className="image-tile">
      <img src={imgSrc} alt={label} loading="lazy" />
      <span className="image-tile-label">{label}</span>
    </div>
  );
}

// ── Processing panel ─────────────────────────────────────────

function ProcessingPanel({ file, previewUrl }) {
  const [results, setResults] = useState({});   // { opId: { image, description } }
  const [loading, setLoading] = useState(null); // opId currently loading
  const [error, setError] = useState(null);
  const [activeOp, setActiveOp] = useState(null);

  const runOp = async (opId) => {
    if (!file) return;
    setActiveOp(opId);
    setError(null);

    // Return cached result immediately
    if (results[opId]) return;

    setLoading(opId);
    try {
      const data = await processImage(file, opId);
      setResults((prev) => ({ ...prev, [opId]: data }));
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(null);
    }
  };

  // Reset when file changes
  useEffect(() => {
    setResults({});
    setActiveOp(null);
    setError(null);
  }, [file]);

  const activeResult = activeOp ? results[activeOp] : null;

  return (
    <section className="card fade-in" id="processing-panel">
      <SectionHeading icon="🔬" title="Image Processing" />

      {/* Comparison grid: original always shown */}
      <div className="image-comparison-grid">
        {previewUrl && (
          <ImageTile
            src={previewUrl}
            label="Original (RGB)"
            isBase64={false}
          />
        )}
        {activeOp && results[activeOp] && (
          <ImageTile
            src={results[activeOp].image}
            label={OPERATIONS.find(o => o.id === activeOp)?.name || activeOp}
          />
        )}
        {loading && (
          <div className="image-tile" style={{ justifyContent: 'center', alignItems: 'center', aspectRatio: '1', background: 'rgba(0,0,0,0.2)', borderRadius: 'var(--radius-md)' }}>
            <div className="spinner" />
          </div>
        )}
      </div>

      <div className="divider" />

      {/* Operation selector */}
      <p className="section-label">Choose a processing operation</p>
      <div className="ops-grid">
        {OPERATIONS.map((op) => (
          <button
            key={op.id}
            id={`op-btn-${op.id}`}
            className={`op-btn${activeOp === op.id ? ' active' : ''}`}
            onClick={() => runOp(op.id)}
            disabled={!file || loading !== null}
            aria-pressed={activeOp === op.id}
          >
            <span className="op-btn-icon">{op.icon}</span>
            <span className="op-btn-name">{op.name}</span>
            <span className="op-btn-desc">{op.desc}</span>
          </button>
        ))}
      </div>

      {/* Operation description */}
      {activeResult?.description && (
        <div className="alert alert-info" style={{ marginTop: 'var(--space-4)' }}>
          <span className="alert-icon">ℹ</span>
          <span style={{ fontSize: '0.83rem' }}>{activeResult.description}</span>
        </div>
      )}

      {error && <Alert type="error">{error}</Alert>}
    </section>
  );
}

// ── Prediction panel ─────────────────────────────────────────

function PredictionPanel({ file, modelReady }) {
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [originalImg, setOriginalImg] = useState(null);

  // Reset when file changes
  useEffect(() => {
    setPrediction(null);
    setError(null);
    setOriginalImg(null);
  }, [file]);

  const classify = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setPrediction(null);
    try {
      const data = await predictImage(file);
      setPrediction(data);
      if (data.original_image) setOriginalImg(data.original_image);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const diseaseEmoji = (cls) => {
    if (!cls) return '🌿';
    if (cls.includes('healthy')) return '✅';
    if (cls.includes('scab')) return '🍏';
    return '⚠️';
  };

  return (
    <section className="card fade-in" id="prediction-panel">
      <SectionHeading icon="🧠" title="CNN Classification" />

      {!modelReady && (
        <Alert type="warning">
          Model not loaded. Train the CNN in Google Colab and copy artifacts to{' '}
          <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8em' }}>
            backend/models/
          </code>
          . See <code>training/README.md</code>.
        </Alert>
      )}

      <button
        id="classify-btn"
        className="btn btn-primary w-full"
        style={{ marginTop: 'var(--space-4)', marginBottom: 'var(--space-4)' }}
        onClick={classify}
        disabled={!file || !modelReady || loading}
        aria-busy={loading}
      >
        {loading ? (
          <><div className="spinner" style={{ width: 18, height: 18, borderWidth: 2 }} /> Classifying…</>
        ) : (
          '🔍 Classify Leaf'
        )}
      </button>

      {error && <Alert type="error">{error}</Alert>}

      {prediction && (
        <div className="prediction-panel">
          {/* Resized input image (what the model actually saw) */}
          {originalImg && (
            <div style={{ marginBottom: 'var(--space-4)' }}>
              <p className="section-label">Model input (128 × 128)</p>
              <ImageTile src={originalImg} label="Resized input" />
            </div>
          )}

          {/* Main result */}
          <div className="prediction-main">
            <span className="prediction-icon">{diseaseEmoji(prediction.predicted_class)}</span>
            <div>
              <div className="prediction-name" id="prediction-result">
                {prediction.display_name}
              </div>
              <div className="prediction-confidence">
                Confidence:{' '}
                <span className="confidence-value" id="confidence-score">
                  {(prediction.confidence * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          </div>

          {/* Confidence bar for top class */}
          <ConfBar value={prediction.confidence} isTop />

          <div className="divider" />

          {/* Selected display categories only; model predictions remain unchanged. */}
          <p className="section-label">Selected category scores</p>
          <p className="text-muted" style={{ fontSize: '0.78rem', marginBottom: 'var(--space-3)' }}>Showing the three selected categories. Scores are the original probabilities from the existing six-class model.</p>
          <div className="scores-list">
            {prediction.all_scores.filter((s) => DISPLAY_FOCUS_CLASSES.has(s.class)).map((s) => {
              const isTop = s.class === prediction.predicted_class;
              return (
                <div key={s.class} className="score-row">
                  <div className="score-row-header">
                    <span className={`score-class-name${isTop ? ' is-top' : ''}`}>
                      {s.display_name}
                    </span>
                    <span className={`score-pct${isTop ? ' is-top' : ''}`}>
                      {(s.score * 100).toFixed(2)}%
                    </span>
                  </div>
                  <ConfBar value={s.score} isTop={isTop} />
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}

// ── Training & evaluation section ────────────────────────────

function TrainingSection() {
  const [data, setData] = useState(null);
  const [curves, setCurves] = useState(null);
  const [cm, setCm] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      setLoading(true);
      try {
        const td = await fetchTrainingData();
        if (!cancelled) setData(td);

        if (td.plots?.training_curves) {
          const img = await fetchPlot('training_curves');
          if (!cancelled) setCurves(img);
        }
        if (td.plots?.confusion_matrix) {
          const img = await fetchPlot('confusion_matrix');
          if (!cancelled) setCm(img);
        }
      } catch (err) {
        if (!cancelled) setError(err.message);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => { cancelled = true; };
  }, []);

  const notTrained = !data?.history_available && !data?.metrics_available;

  return (
    <section id="training-section" className="training-section">
      <SectionHeading icon="📊" title="Training & Evaluation" />

      {loading && <Spinner label="Loading training data…" />}
      {error && <Alert type="error">{error}</Alert>}

      {!loading && notTrained && (
        <div className="card">
          <Alert type="warning" icon="📋">
            No training data found yet. Train the CNN in Google Colab (see{' '}
            <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85em' }}>training/README.md</code>
            ) and copy the artifacts to <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85em' }}>backend/models/</code>.
          </Alert>
        </div>
      )}

      {/* Test metrics summary */}
      {data?.metrics_available && data.metrics && (
        <div className="card" id="metrics-card" style={{ marginBottom: 'var(--space-6)' }}>
          <p className="section-label">Test set performance</p>
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-value">
                {(data.metrics.test_accuracy * 100).toFixed(1)}%
              </div>
              <div className="metric-label">Test Accuracy</div>
            </div>
            <div className="metric-card">
              <div className="metric-value">
                {data.metrics.num_test_images}
              </div>
              <div className="metric-label">Test Images</div>
            </div>
            <div className="metric-card">
              <div className="metric-value">
                {data.metrics.training_config?.epochs_run ?? '—'}
              </div>
              <div className="metric-label">Epochs Trained</div>
            </div>
            <div className="metric-card">
              <div className="metric-value">
                {data.metrics.training_config?.train_images ?? '—'}
              </div>
              <div className="metric-label">Train Images</div>
            </div>
          </div>
        </div>
      )}

      {/* Plots */}
      {(curves || cm) && (
        <div className="plots-grid">
          {curves && (
            <div className="card" id="training-curves-card">
              <p className="section-label">Training history</p>
              <img
                src={`data:image/png;base64,${curves}`}
                alt="Training and validation accuracy and loss curves"
                className="plot-img"
              />
              <p className="text-muted" style={{ marginTop: 8 }}>
                Blue: training · Red: validation. Gaps indicate overfitting.
              </p>
            </div>
          )}
          {cm && (
            <div className="card" id="confusion-matrix-card">
              <p className="section-label">Confusion matrix (row-normalised)</p>
              <img
                src={`data:image/png;base64,${cm}`}
                alt="Confusion matrix showing per-class prediction accuracy"
                className="plot-img"
              />
              <p className="text-muted" style={{ marginTop: 8 }}>
                Each cell shows the fraction of true-class images predicted as each class.
                Diagonal = correct.
              </p>
            </div>
          )}
        </div>
      )}

      {/* Per-class report table */}
      {data?.metrics?.classification_report && (
        <div className="card" style={{ marginTop: 'var(--space-6)', overflowX: 'auto' }} id="class-report-card">
          <p className="section-label">Per-class classification report</p>
          <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--color-border)' }}>
                {['Class', 'Precision', 'Recall', 'F1-score', 'Support'].map(h => (
                  <th key={h} style={{ padding: '8px 12px', textAlign: 'left', color: 'var(--color-text-muted)', fontWeight: 600 }}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.metrics.class_names?.filter((cls) => DISPLAY_FOCUS_CLASSES.has(cls)).map((cls) => {
                const row = data.metrics.classification_report[cls];
                if (!row) return null;
                return (
                  <tr key={cls} style={{ borderBottom: '1px solid rgba(255,255,255,0.04)' }}>
                    <td style={{ padding: '8px 12px', color: 'var(--color-text-primary)', fontWeight: 500 }}>{cls.replace('___', ' — ').replace('_', ' ')}</td>
                    <td style={{ padding: '8px 12px', color: 'var(--color-text-secondary)', fontFamily: 'var(--font-mono)' }}>{(row.precision * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: 'var(--color-text-secondary)', fontFamily: 'var(--font-mono)' }}>{(row.recall * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: 'var(--color-primary)', fontFamily: 'var(--font-mono)', fontWeight: 600 }}>{(row['f1-score'] * 100).toFixed(1)}%</td>
                    <td style={{ padding: '8px 12px', color: 'var(--color-text-muted)', fontFamily: 'var(--font-mono)' }}>{row.support}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

// ── Hero header ──────────────────────────────────────────────

function Hero({ health }) {
  const modelReady = health?.model_ready ?? null;
  return (
    <header className="hero" role="banner">
      <div className="hero-logo">
        <div className="hero-icon" aria-hidden="true">🌿</div>
      </div>
      <h1>LeafLens</h1>
      <p className="hero-tagline">
        Plant Leaf Image Processing &amp; Disease Classification
        using a Convolutional Neural Network trained from scratch.
      </p>
      <div className="hero-status-bar" id="status-bar">
        <span>🖥 Backend:</span>
        {health === null ? (
          <span className="badge badge-muted">Connecting…</span>
        ) : health === 'error' ? (
          <span className="badge badge-error">Offline</span>
        ) : (
          <span className="badge badge-success">Online</span>
        )}
        <span>🧠 Model:</span>
        {modelReady === null ? (
          <span className="badge badge-muted">—</span>
        ) : modelReady ? (
          <span className="badge badge-success">
            Loaded · {health.num_classes} classes
          </span>
        ) : (
          <span className="badge badge-warning">Not trained</span>
        )}
      </div>
    </header>
  );
}

// ── Root App component ───────────────────────────────────────

export default function App() {
  const [health, setHealth] = useState(null);     // null = loading, 'error' = offline
  const [file, setFile] = useState(null);         // uploaded File object
  const [previewUrl, setPreviewUrl] = useState(null); // object URL for preview

  // Poll health on mount
  useEffect(() => {
    let cancelled = false;

    async function checkHealth() {
      try {
        const data = await fetchHealth();
        if (!cancelled) setHealth(data);
      } catch {
        if (!cancelled) setHealth('error');
      }
    }

    checkHealth();
    // Re-check every 15 s so status badge updates when Flask starts
    const interval = setInterval(checkHealth, 15000);
    return () => { cancelled = true; clearInterval(interval); };
  }, []);

  const handleFileSelect = useCallback((newFile) => {
    // Revoke old object URL to avoid memory leaks
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(newFile);
    setPreviewUrl(URL.createObjectURL(newFile));
  }, [previewUrl]);

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
  };

  const modelReady = health && health !== 'error' && health.model_ready;

  return (
    <div className="app">
      {/* 1. Hero */}
      <Hero health={health} />

      <main className="main-content" id="main">

        {/* 2. Upload control + reset */}
        <div className="card" id="upload-card" style={{ marginBottom: 'var(--space-6)' }}>
          <SectionHeading icon="📷" title="Upload a Leaf Image" />
          <UploadZone onFileSelect={handleFileSelect} hasFile={!!file} />
          {file && (
            <div style={{ marginTop: 'var(--space-4)', display: 'flex', gap: 'var(--space-3)', alignItems: 'center' }}>
              <span className="badge badge-success" id="filename-badge">
                📎 {file.name}
              </span>
              <button id="reset-btn" className="btn btn-ghost" onClick={handleReset} style={{ padding: '5px 12px', fontSize: '0.8rem' }}>
                ✕ Reset
              </button>
            </div>
          )}
        </div>

        {/* 3. Two-column: processing + prediction */}
        {file ? (
          <div className="layout-grid" id="analysis-grid">
            <ProcessingPanel file={file} previewUrl={previewUrl} />
            <PredictionPanel file={file} modelReady={modelReady} />
          </div>
        ) : (
          <div className="card text-center" id="prompt-card" style={{ padding: 'var(--space-10)', color: 'var(--color-text-muted)' }}>
            <span style={{ fontSize: '2.5rem' }}>☝️</span>
            <p style={{ marginTop: 'var(--space-4)', fontSize: '0.95rem' }}>
              Upload a leaf image above to start processing and classification.
            </p>
          </div>
        )}

        {/* 4. Training evaluation section */}
        <TrainingSection />

        {/* 5. Educational disclaimer */}
        <footer className="disclaimer" id="disclaimer" role="contentinfo">
          <p>
            ⚠️ <strong>Educational use only.</strong> LeafLens is a college project
            demonstrating CNN-based image classification. It is <strong>not</strong> a
            professional plant disease diagnostic tool. Do not rely on its predictions
            for agricultural decisions. Always consult a trained agronomist or plant
            pathologist for crop health issues.
          </p>
          <p style={{ marginTop: 8 }}>
            Model trained on PlantVillage dataset · 3 categories displayed · CNN from scratch · TensorFlow / Keras
          </p>
        </footer>
      </main>
    </div>
  );
}
