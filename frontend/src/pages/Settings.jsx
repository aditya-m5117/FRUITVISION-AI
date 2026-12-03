import React from 'react';
import { Database, Sliders } from 'lucide-react';
import ModelSelector from '../components/ModelSelector';

export default function Settings({
  selectedModel,
  onModelChange,
  modelStatus,
  confidenceThreshold,
  onConfidenceChange,
  videoFrameInterval,
  onVideoFrameIntervalChange,
  cameraIntervalMs,
  onCameraIntervalChange,
}) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-header">
          <div className="card-title">
            <Sliders size={17} color="#E8B931" />
            <span>Inference & Performance Settings</span>
          </div>
        </div>

        <ModelSelector
          selectedModel={selectedModel}
          onChange={onModelChange}
          modelStatus={modelStatus}
        />

        <div className="two-col-grid">
          <div className="field-group">
            <label className="field-label">
              <span>Confidence Threshold</span>
              <strong style={{ color: 'var(--accent)' }}>
                {Math.round(confidenceThreshold * 100)}%
              </strong>
            </label>
            <input
              type="range"
              min="0.1"
              max="0.95"
              step="0.05"
              value={confidenceThreshold}
              onChange={(e) => onConfidenceChange(Number(e.target.value))}
            />
          </div>

          <div className="field-group">
            <label className="field-label">
              <span>Default Video Frame Sampling Interval</span>
              <strong style={{ color: 'var(--accent)' }}>
                Every {videoFrameInterval} frames
              </strong>
            </label>
            <input
              type="range"
              min="1"
              max="30"
              step="1"
              value={videoFrameInterval}
              onChange={(e) => onVideoFrameIntervalChange(Number(e.target.value))}
            />
          </div>

          <div className="field-group">
            <label className="field-label">
              <span>Live Camera Request Interval</span>
              <strong style={{ color: 'var(--accent)' }}>{cameraIntervalMs} ms</strong>
            </label>
            <input
              type="range"
              min="200"
              max="1500"
              step="50"
              value={cameraIntervalMs}
              onChange={(e) => onCameraIntervalChange(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div className="card-title">
            <Database size={17} color="#E8B931" />
            <span>Dataset & Model Diagnostics</span>
          </div>
        </div>

        <div className="count-row">
          <span>Fruits-360 Classification Dataset</span>
          <strong>
            {modelStatus?.dataset?.fruits360_available
              ? `${modelStatus.dataset.fruits360_total_classes} total categories available`
              : 'Not extracted'}
          </strong>
        </div>

        <div className="count-row">
          <span>CNN Trained Classes ({modelStatus?.cnn?.num_classes || 0})</span>
          <span style={{ color: 'var(--text-secondary)', fontSize: '0.78rem', textAlign: 'right' }}>
            {modelStatus?.cnn?.classes?.length
              ? modelStatus.cnn.classes.join(', ')
              : 'Not trained yet'}
          </span>
        </div>

        <div className="count-row">
          <span>Annotated Object Detection Dataset (Pascal VOC)</span>
          <strong>
            {modelStatus?.dataset?.voc_detection_available
              ? 'Available (apple, banana, orange)'
              : 'Not present'}
          </strong>
        </div>

        <div className="count-row">
          <span>YOLO Model Weights</span>
          <span style={{ color: 'var(--text-secondary)', fontSize: '0.78rem' }}>
            {modelStatus?.yolo?.available
              ? `Loaded (${modelStatus.yolo.classes?.join(', ')})`
              : 'Missing (backend/models/best.pt)'}
          </span>
        </div>
      </div>
    </div>
  );
}
