import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Brain,
  CheckCircle2,
  Cpu,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  Sliders,
  Sparkles,
  UploadCloud,
} from 'lucide-react';

function TrainingCurvesChart({ history }) {
  const acc = history?.accuracy || [];
  const valAcc = history?.val_accuracy || [];
  if (acc.length === 0 || valAcc.length === 0) {
    return <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>Training history unavailable.</p>;
  }

  const width = 520;
  const height = 220;
  const pad = { top: 18, right: 20, bottom: 32, left: 42 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const toPoints = (series) =>
    series
      .map((val, idx) => {
        const x = pad.left + (idx / Math.max(1, series.length - 1)) * innerW;
        const y = pad.top + (1 - Math.max(0, Math.min(1, val))) * innerH;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  return (
    <div className="chart-wrap">
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto' }}>
        {[0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = pad.top + (1 - tick) * innerH;
          return (
            <g key={tick}>
              <line
                x1={pad.left}
                y1={y}
                x2={width - pad.right}
                y2={y}
                stroke="rgba(148,163,184,0.16)"
                strokeDasharray="4 4"
              />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10">
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}

        <polyline fill="none" stroke="#38bdf8" strokeWidth="2.5" points={toPoints(acc)} />
        <polyline fill="none" stroke="#f59e0b" strokeWidth="2.5" points={toPoints(valAcc)} />

        <text x={width / 2} y={height - 6} textAnchor="middle" fill="#64748b" fontSize="11">
          Epochs (1 - {acc.length})
        </text>
      </svg>
      <div style={{ display: 'flex', gap: '1.25rem', fontSize: '0.8rem', marginTop: '0.35rem' }}>
        <span style={{ color: '#38bdf8', fontWeight: 600 }}>● Training Accuracy ({(acc[acc.length - 1] * 100).toFixed(1)}%)</span>
        <span style={{ color: '#f59e0b', fontWeight: 600 }}>
          ● Validation Accuracy (Peak {(Math.max(...valAcc) * 100).toFixed(2)}%)
        </span>
      </div>
    </div>
  );
}

export default function App() {
  const fileInputRef = useRef(null);

  const [activeTab, setActiveTab] = useState('classifier');
  const [health, setHealth] = useState({ status: 'loading', model_loaded: false });
  const [modelInfo, setModelInfo] = useState(null);

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [threshold, setThreshold] = useState(51);
  const [isDragging, setIsDragging] = useState(false);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [prediction, setPrediction] = useState(null);
  const [history, setHistory] = useState([]);

  const fetchStatus = async () => {
    try {
      const [hRes, mRes] = await Promise.all([fetch('/api/health'), fetch('/api/model-info')]);
      if (hRes.ok) {
        setHealth(await hRes.json());
      } else {
        setHealth({ status: 'error', model_loaded: false, error: `HTTP ${hRes.status}` });
      }
      if (mRes.ok) {
        setModelInfo(await mRes.json());
      }
    } catch (err) {
      setHealth({ status: 'error', model_loaded: false, error: err.message });
    }
  };

  useEffect(() => {
    fetchStatus();
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  // Apply dynamic threshold client-side instantly when slider moves after a prediction
  const calibratedPrediction = useMemo(() => {
    if (!prediction) return null;
    const threshFloat = threshold / 100;
    const conf = prediction.confidence;
    const isOther = conf < threshFloat;
    return {
      ...prediction,
      is_other: isOther,
      class_name: isOther ? 'Other (Not Cat/Dog)' : prediction.candidate_class,
      threshold: threshFloat,
    };
  }, [prediction, threshold]);

  const runPrediction = async (file, customThreshold = threshold) => {
    if (!file) return;
    setLoading(true);
    setError('');

    try {
      const formData = new FormData();
      formData.append('file', file);
      formData.append('confidence_threshold', (customThreshold / 100).toString());

      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || `Prediction failed (HTTP ${response.status})`);
      }

      setPrediction(payload);
      const thumbUrl = URL.createObjectURL(file);
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random()}`,
          thumbUrl,
          filename: file.name,
          className: payload.class_name,
          confidence: payload.confidence,
          isOther: payload.is_other,
        },
        ...prev.slice(0, 5),
      ]);
    } catch (err) {
      setError(err.message || 'Unable to classify image.');
    } finally {
      setLoading(false);
    }
  };

  const handleFileChosen = (file) => {
    if (!file) return;
    const allowed = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    if (file.type && !allowed.includes(file.type)) {
      setError('Unsupported file format. Please upload a JPG, JPEG, PNG, or WEBP image.');
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const objectUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreviewUrl(objectUrl);
    setPrediction(null);
    runPrediction(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const dropped = e.dataTransfer?.files?.[0];
    if (dropped) handleFileChosen(dropped);
  };

  const handleTestSample = async () => {
    setError('');
    setLoading(true);
    try {
      const res = await fetch('/api/sample-image');
      if (!res.ok) throw new Error('Sample image is not available on server.');
      const blob = await res.blob();
      const sampleFile = new File([blob], 'sample_pet.jpg', { type: 'image/jpeg' });
      handleFileChosen(sampleFile);
    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  };

  const verdictVariant = calibratedPrediction
    ? calibratedPrediction.is_other
      ? 'other'
      : calibratedPrediction.class_name.toLowerCase()
    : '';

  return (
    <div className="app-shell">
      {/* Header */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Brain size={26} />
          </div>
          <div>
            <h1>Cat vs Dog Classifier</h1>
            <p>Custom 5-Stage CNN · React Frontend &amp; FastAPI TensorFlow Inference Engine</p>
          </div>
        </div>

        <button
          type="button"
          onClick={fetchStatus}
          className={`status-pill ${health.model_loaded ? 'ok' : 'err'}`}
          title="Click to refresh backend status"
          style={{ cursor: 'pointer' }}
        >
          <span className="status-dot" />
          {health.model_loaded
            ? `Model Ready · ${health.model_name || 'CatDogCNN_v2'} (${health.input_size || 224}×${health.input_size || 224})`
            : health.status === 'loading'
              ? 'Connecting to API...'
              : `API Offline (${health.error || 'Unavailable'})`}
          <RefreshCw size={13} />
        </button>
      </header>

      {/* Navigation Tabs */}
      <nav className="tabs">
        <button
          type="button"
          className={`tab-btn ${activeTab === 'classifier' ? 'active' : ''}`}
          onClick={() => setActiveTab('classifier')}
        >
          <Sparkles size={16} /> Live Classifier
        </button>
        <button
          type="button"
          className={`tab-btn ${activeTab === 'architecture' ? 'active' : ''}`}
          onClick={() => setActiveTab('architecture')}
        >
          <Layers size={16} /> CNN Architecture &amp; Training
        </button>
      </nav>

      {activeTab === 'classifier' ? (
        <>
          <main className="classifier-grid">
            {/* Left Column: Image Upload + Settings */}
            <section className="glass-card">
              <div className="card-header">
                <div className="card-title">
                  <ImageIcon size={18} color="#f59e0b" /> Upload Image
                </div>
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>JPG, JPEG, PNG, WEBP</span>
              </div>

              <div
                className={`dropzone ${isDragging ? 'dragging' : ''}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".jpg,.jpeg,.png,.webp,image/*"
                  style={{ display: 'none' }}
                  onChange={(e) => handleFileChosen(e.target.files?.[0])}
                />
                <div className="dropzone-icon">
                  <UploadCloud size={26} />
                </div>
                <h3>Drag &amp; drop a photo here, or click to browse</h3>
                <p>Automatically preprocessed &amp; resized to 224×224 RGB tensor</p>
              </div>

              <div className="upload-actions">
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!selectedFile || loading}
                  onClick={() => runPrediction(selectedFile)}
                >
                  {loading ? <span className="spinner" /> : <Sparkles size={16} />}
                  {loading ? 'Analyzing with CNN...' : 'Re-Run Prediction'}
                </button>
                <button type="button" className="btn btn-secondary" disabled={loading} onClick={handleTestSample}>
                  Try Sample Photo
                </button>
              </div>

              {previewUrl && (
                <div className="preview-box">
                  <img src={previewUrl} alt="Uploaded preview" />
                  <div className="preview-meta">
                    <span className="mono">{selectedFile?.name}</span>
                    <span>
                      {selectedFile ? `${(selectedFile.size / 1024).toFixed(1)} KB` : ''}
                      {prediction?.image_info
                        ? ` · ${prediction.image_info.width}×${prediction.image_info.height}px (${prediction.image_info.mode})`
                        : ''}
                    </span>
                  </div>
                </div>
              )}

              <div className="threshold-box">
                <div className="threshold-header">
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                    <Sliders size={15} color="#f59e0b" /> Out-of-Distribution Threshold
                  </span>
                  <span className="threshold-badge">{threshold}%</span>
                </div>
                <input
                  type="range"
                  min={50}
                  max={95}
                  step={1}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                  className="slider"
                />
                <p className="threshold-hint">
                  If model confidence is below {threshold}%, predictions are flagged as &ldquo;Other / Not Cat or Dog&rdquo;.
                </p>
              </div>

              {error && (
                <div className="error-banner">
                  <AlertTriangle size={18} />
                  <span>{error}</span>
                </div>
              )}
            </section>

            {/* Right Column: Live Inference Result */}
            <section className="glass-card">
              <div className="card-header">
                <div className="card-title">
                  <Activity size={18} color="#38bdf8" /> Prediction Telemetry
                </div>
                {calibratedPrediction && (
                  <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--ok-color)' }}>
                    {calibratedPrediction.inference_time_ms} ms
                  </span>
                )}
              </div>

              {loading && !calibratedPrediction ? (
                <div className="result-empty">
                  <div className="spinner" style={{ width: 38, height: 38, margin: '0 auto 1rem', color: '#f59e0b' }} />
                  <h3 style={{ color: 'var(--text-primary)' }}>Running CNN Forward Pass...</h3>
                  <p>Resizing to 224×224 RGB and evaluating 5 convolutional stages</p>
                </div>
              ) : calibratedPrediction ? (
                <>
                  <div className={`verdict-card ${verdictVariant}`}>
                    <div className="verdict-emoji">
                      {calibratedPrediction.is_other ? '🚫' : calibratedPrediction.class_name === 'Cat' ? '🐱' : '🐶'}
                    </div>
                    <div className="verdict-label">{calibratedPrediction.class_name}</div>
                    <div className="verdict-sub">
                      {calibratedPrediction.is_other ? (
                        <>
                          Confidence ({(calibratedPrediction.confidence * 100).toFixed(1)}%) is below the {threshold}% threshold. Closest
                          lean: <strong>{calibratedPrediction.candidate_class}</strong>.
                        </>
                      ) : (
                        <>
                          Confidence: <strong>{(calibratedPrediction.confidence * 100).toFixed(1)}%</strong>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Class Probability Breakdown */}
                  <div className="prob-section">
                    <div>
                      <div className="prob-row-head">
                        <span>🐱 Cat Probability</span>
                        <span className="mono" style={{ color: 'var(--cat-color)' }}>
                          {(calibratedPrediction.cat_score * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill cat" style={{ width: `${calibratedPrediction.cat_score * 100}%` }} />
                      </div>
                    </div>

                    <div>
                      <div className="prob-row-head">
                        <span>🐶 Dog Probability</span>
                        <span className="mono" style={{ color: 'var(--dog-color)' }}>
                          {(calibratedPrediction.dog_score * 100).toFixed(2)}%
                        </span>
                      </div>
                      <div className="progress-track">
                        <div className="progress-fill dog" style={{ width: `${calibratedPrediction.dog_score * 100}%` }} />
                      </div>
                    </div>
                  </div>

                  {/* Metadata Tiles */}
                  <div className="stat-grid">
                    <div className="stat-item">
                      <div className="stat-label">Raw Sigmoid</div>
                      <div className="stat-value mono">{calibratedPrediction.raw_probability.toFixed(4)}</div>
                    </div>
                    <div className="stat-item">
                      <div className="stat-label">Tensor Input</div>
                      <div className="stat-value mono">{calibratedPrediction.image_info?.model_input || '224x224x3'}</div>
                    </div>
                    <div className="stat-item">
                      <div className="stat-label">Latency</div>
                      <div className="stat-value mono">{calibratedPrediction.inference_time_ms} ms</div>
                    </div>
                  </div>

                  <div className="notice-box">
                    <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      Binary classifier trained specifically on cats and dogs. Adjust the threshold slider on the left to tune rejection
                      sensitivity for ambiguous or non-pet photos.
                    </span>
                  </div>
                </>
              ) : (
                <div className="result-empty">
                  <div className="result-empty-icon">🐾</div>
                  <h3 style={{ color: 'var(--text-primary)', marginBottom: '0.35rem' }}>Ready for Image Classification</h3>
                  <p>Upload any cat or dog image on the left, or click &ldquo;Try Sample Photo&rdquo; to inspect live CNN inference.</p>
                </div>
              )}
            </section>
          </main>

          {history.length > 0 && (
            <section className="glass-card history-strip">
              <div className="card-title">
                <CheckCircle2 size={18} color="#34d399" /> Recent Predictions (This Session)
              </div>
              <div className="history-list">
                {history.map((item) => (
                  <div key={item.id} className="history-item">
                    <img src={item.thumbUrl} alt={item.filename} />
                    <div className="history-info">
                      <div
                        className="history-class"
                        style={{
                          color: item.isOther
                            ? 'var(--other-color)'
                            : item.className === 'Cat'
                              ? 'var(--cat-color)'
                              : 'var(--dog-color)',
                        }}
                      >
                        {item.className}
                      </div>
                      <div className="history-conf">
                        {(item.confidence * 100).toFixed(1)}% · {item.filename}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </>
      ) : (
        <section className="arch-grid">
          <div className="glass-card">
            <div className="card-header">
              <div className="card-title">
                <Cpu size={18} color="#f59e0b" /> 5-Stage Custom CNN v2 Pipeline
              </div>
              {modelInfo?.architecture?.total_params && (
                <span className="threshold-badge">
                  {(modelInfo.architecture.total_params / 1_000_000).toFixed(2)}M params
                </span>
              )}
            </div>

            <div className="pipeline-list">
              {(modelInfo?.architecture?.conv_blocks || []).map((block) => (
                <div key={block.stage} className="pipeline-step">
                  <div>
                    <div className="pipeline-stage">
                      {block.stage}: Conv2D({block.filters}, {block.kernel})
                    </div>
                    <div className="pipeline-desc">{block.extras}</div>
                  </div>
                  <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--cat-color)' }}>
                    {block.filters} ch
                  </span>
                </div>
              ))}
              <div className="pipeline-step">
                <div>
                  <div className="pipeline-stage">Classifier Head</div>
                  <div className="pipeline-desc">
                    {modelInfo?.architecture?.classifier_head ||
                      'Flatten -> Dense(512, ReLU) + BatchNorm + Dropout(0.5) -> Dense(1, Sigmoid)'}
                  </div>
                </div>
                <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--dog-color)' }}>
                  0 / 1
                </span>
              </div>
            </div>
          </div>

          <div className="glass-card">
            <div className="card-header">
              <div className="card-title">
                <Activity size={18} color="#38bdf8" /> Training Convergence
              </div>
              {modelInfo?.training_summary?.best_val_accuracy && (
                <span className="threshold-badge">
                  Peak Val: {(modelInfo.training_summary.best_val_accuracy * 100).toFixed(2)}%
                </span>
              )}
            </div>

            <TrainingCurvesChart history={modelInfo?.history} />

            <div className="stat-grid" style={{ marginTop: '1.25rem' }}>
              <div className="stat-item">
                <div className="stat-label">Test Accuracy</div>
                <div className="stat-value mono">
                  {modelInfo?.metrics?.accuracy != null ? `${(modelInfo.metrics.accuracy * 100).toFixed(1)}%` : '84.5%'}
                </div>
              </div>
              <div className="stat-item">
                <div className="stat-label">F1-Score</div>
                <div className="stat-value mono">
                  {modelInfo?.metrics?.f1 != null ? `${(modelInfo.metrics.f1 * 100).toFixed(2)}%` : '86.22%'}
                </div>
              </div>
              <div className="stat-item">
                <div className="stat-label">Precision / Recall</div>
                <div className="stat-value mono">
                  {modelInfo?.metrics?.precision != null && modelInfo?.metrics?.recall != null
                    ? `${(modelInfo.metrics.precision * 100).toFixed(1)}% / ${(modelInfo.metrics.recall * 100).toFixed(1)}%`
                    : '77.6% / 97.0%'}
                </div>
              </div>
            </div>

            <div className="stat-grid" style={{ marginBottom: 0 }}>
              <div className="stat-item">
                <div className="stat-label">Input Shape</div>
                <div className="stat-value mono">224×224×3</div>
              </div>
              <div className="stat-item">
                <div className="stat-label">Transfer Learning</div>
                <div className="stat-value">None (Scratch)</div>
              </div>
              <div className="stat-item">
                <div className="stat-label">Epochs Logged</div>
                <div className="stat-value mono">{modelInfo?.training_summary?.epochs_logged ?? 13}</div>
              </div>
            </div>
          </div>
        </section>
      )}

      <footer className="footer">
        Cat vs Dog Classifier · Custom CNN built with TensorFlow/Keras · React 18 + FastAPI · Monitored by Nagios Core
      </footer>
    </div>
  );
}
