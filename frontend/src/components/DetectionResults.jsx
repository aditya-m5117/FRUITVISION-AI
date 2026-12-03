import React from 'react';
import { CheckCircle2, Info } from 'lucide-react';

export default function DetectionResults({ result, modelType }) {
  if (!result) {
    return (
      <div className="card">
        <div className="card-header">
          <div className="card-title">Detection Results</div>
        </div>
        <p className="card-desc">
          Run inference on an image, video, or live camera stream to inspect predicted fruit classes, confidence scores, and instance counts.
        </p>
      </div>
    );
  }

  const mode = result.mode || modelType;
  const counts = Object.entries(result.fruit_counts || {});
  const topPredictions = result.top_predictions || [];

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div className="card-title">
          <CheckCircle2 size={17} color="#E8B931" />
          <span>Detection Results</span>
        </div>
        <span className="badge badge-accent">
          {mode === 'yolo' ? 'YOLO Detection' : 'CNN Classification'}
        </span>
      </div>

      <div className="result-highlight">
        <div>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
            {mode === 'yolo' ? 'Top Detected Fruit' : 'Dominant Fruit Class'}
          </div>
          <div style={{ fontSize: '1.25rem', fontWeight: 700, marginTop: 3 }}>
            {result.predicted_class || 'No fruit detected'}
          </div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>Confidence</div>
          <div style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--accent)', marginTop: 3 }}>
            {Number(result.confidence || 0).toFixed(1)}%
          </div>
        </div>
      </div>

      <div className="count-row">
        <span style={{ color: 'var(--text-secondary)' }}>Total Fruits Detected</span>
        <strong>{result.total_fruits ?? 0}</strong>
      </div>

      {counts.length > 0 && (
        <div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: 8 }}>
            Individual Fruit Counts
          </div>
          <div className="count-list">
            {counts.map(([name, count]) => (
              <div className="count-row" key={name}>
                <span>{name}</span>
                <span className="badge badge-accent">{count}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {mode === 'cnn' && topPredictions.length > 0 && (
        <div>
          <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginBottom: 8 }}>
            Top CNN Class Probabilities
          </div>
          <div className="count-list">
            {topPredictions.map((item) => (
              <div className="count-row" key={item.class_name}>
                <span>{item.class_name}</span>
                <span style={{ color: 'var(--accent)', fontWeight: 600 }}>
                  {Number(item.confidence).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="notice notice-info">
        <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        <span>
          {mode === 'cnn'
            ? 'CNN Classification identifies the dominant fruit in the image using the Fruits-360 classifier and does not provide bounding boxes.'
            : 'YOLO Object Detection localizes multiple fruits with bounding boxes and counts each detected object.'}
        </span>
      </div>
    </div>
  );
}
