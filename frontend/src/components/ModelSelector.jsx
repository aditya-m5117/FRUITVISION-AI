import React from 'react';
import { AlertTriangle, Box, Layers } from 'lucide-react';

export default function ModelSelector({ selectedModel, onChange, modelStatus, disabled = false }) {
  const cnnReady = Boolean(modelStatus?.cnn?.available);
  const yoloReady = Boolean(modelStatus?.yolo?.available);

  return (
    <div>
      <div className="model-selector">
        <button
          type="button"
          disabled={disabled || !cnnReady}
          className={`model-option ${selectedModel === 'cnn' ? 'selected' : ''}`}
          onClick={() => onChange('cnn')}
        >
          <div className="model-option-head">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Layers size={15} color="#E8B931" />
              CNN Classification
            </span>
            <span className={`badge ${cnnReady ? 'badge-success' : 'badge-danger'}`}>
              {cnnReady ? `${modelStatus?.cnn?.num_classes || 0} Classes` : 'Unavailable'}
            </span>
          </div>
          <div className="model-option-sub">
            Trained on Fruits-360. Predicts the dominant fruit class and confidence (no bounding boxes).
          </div>
        </button>

        <button
          type="button"
          disabled={disabled || !yoloReady}
          className={`model-option ${selectedModel === 'yolo' ? 'selected' : ''}`}
          onClick={() => onChange('yolo')}
        >
          <div className="model-option-head">
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Box size={15} color="#E8B931" />
              YOLO Object Detection
            </span>
            <span className={`badge ${yoloReady ? 'badge-success' : 'badge-danger'}`}>
              {yoloReady ? `${modelStatus?.yolo?.num_classes || 0} Classes` : 'Missing Weights'}
            </span>
          </div>
          <div className="model-option-sub">
            Detects and localizes multiple fruit instances with bounding boxes and per-fruit counts.
          </div>
        </button>
      </div>

      {!yoloReady && (
        <div className="notice notice-warn" style={{ marginBottom: 14 }}>
          <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>YOLO Detection Disabled:</strong>{' '}
            {modelStatus?.yolo?.message ||
              'YOLO weights (backend/models/best.pt) are missing. Fruits-360 only provides image-level labels without bounding boxes.'}
          </div>
        </div>
      )}
    </div>
  );
}
