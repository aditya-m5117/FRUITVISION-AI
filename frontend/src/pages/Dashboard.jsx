import React from 'react';
import {
  Activity,
  ArrowRight,
  Award,
  Box,
  Camera,
  Image as ImageIcon,
  Layers,
  Scan,
  Video,
} from 'lucide-react';
import StatCard from '../components/StatCard';

export default function Dashboard({ modelStatus, analytics, onNavigate }) {
  const recent = analytics?.recent_history || [];
  const latestConfidence = recent[0]?.top_confidence
    ? `${Number(recent[0].top_confidence).toFixed(1)}%`
    : modelStatus?.cnn?.test_accuracy
      ? `${modelStatus.cnn.test_accuracy}%`
      : '—';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="stats-grid">
        <StatCard
          label="Total Fruits Detected"
          value={analytics?.total_fruits_recognized ?? 0}
          hint="Across images, videos, and camera"
          icon={Scan}
        />
        <StatCard
          label="Unique Fruit Classes"
          value={analytics?.unique_fruits_recognized ?? 0}
          hint={`${modelStatus?.cnn?.num_classes || 0} CNN classes loaded`}
          icon={Layers}
        />
        <StatCard
          label="Current Confidence"
          value={latestConfidence}
          hint={recent[0] ? `Latest: ${recent[0].top_fruit || 'N/A'}` : 'Model test benchmark'}
          icon={Award}
        />
        <StatCard
          label="Frames Processed"
          value={analytics?.total_frames_processed ?? 0}
          hint={`${analytics?.total_images_processed || 0} images · ${analytics?.total_videos_processed || 0} videos`}
          icon={Activity}
        />
      </div>

      <div className="two-col-grid">
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div className="card-title">
              <Layers size={17} color="#E8B931" />
              <span>CNN Classification Engine</span>
            </div>
            <span
              className={`badge ${
                modelStatus?.cnn?.available ? 'badge-success' : 'badge-danger'
              }`}
            >
              {modelStatus?.cnn?.available ? 'Ready' : 'Not Trained'}
            </span>
          </div>
          <p className="card-desc">
            TensorFlow/Keras convolutional classifier trained on the Fruits-360 dataset (100×100 RGB). Identifies the single dominant fruit class in an image or frame without generating bounding boxes.
          </p>
          <div className="count-row">
            <span>Trained Classes</span>
            <strong>{modelStatus?.cnn?.num_classes ?? 0}</strong>
          </div>
          <div className="count-row">
            <span>Test Set Accuracy</span>
            <strong style={{ color: 'var(--accent)' }}>
              {modelStatus?.cnn?.test_accuracy != null
                ? `${modelStatus.cnn.test_accuracy}%`
                : 'N/A'}
            </strong>
          </div>
        </div>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="card-header" style={{ marginBottom: 0 }}>
            <div className="card-title">
              <Box size={17} color="#E8B931" />
              <span>YOLO Object Detection Engine</span>
            </div>
            <span
              className={`badge ${
                modelStatus?.yolo?.available ? 'badge-success' : 'badge-danger'
              }`}
            >
              {modelStatus?.yolo?.available ? 'Ready' : 'Weights Missing'}
            </span>
          </div>
          <p className="card-desc">
            Ultralytics YOLO detector trained separately on bounding-box annotated fruit images. Localizes multiple fruits simultaneously, draws bounding boxes, and counts each instance.
          </p>
          <div className="count-row">
            <span>Detection Classes</span>
            <strong>
              {modelStatus?.yolo?.classes?.length
                ? modelStatus.yolo.classes.join(', ')
                : 'None loaded'}
            </strong>
          </div>
          <div className="count-row">
            <span>Validation mAP@50</span>
            <strong style={{ color: 'var(--accent)' }}>
              {modelStatus?.yolo?.map50 != null ? `${modelStatus.yolo.map50}%` : 'N/A'}
            </strong>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Quick Launch Input Modes</div>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 12 }}>
          <button
            type="button"
            className="model-option"
            onClick={() => onNavigate('image')}
          >
            <div className="model-option-head">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <ImageIcon size={16} color="#E8B931" />
                Image Detection
              </span>
              <ArrowRight size={15} color="#A1A1AA" />
            </div>
            <div className="model-option-sub">
              Upload JPG, JPEG, or PNG images for instant CNN classification or YOLO box detection.
            </div>
          </button>

          <button
            type="button"
            className="model-option"
            onClick={() => onNavigate('video')}
          >
            <div className="model-option-head">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <Video size={16} color="#E8B931" />
                Video Detection
              </span>
              <ArrowRight size={15} color="#A1A1AA" />
            </div>
            <div className="model-option-sub">
              Process MP4, AVI, and MOV videos frame by frame with configurable sampling intervals.
            </div>
          </button>

          <button
            type="button"
            className="model-option"
            onClick={() => onNavigate('camera')}
          >
            <div className="model-option-head">
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                <Camera size={16} color="#E8B931" />
                Live Camera
              </span>
              <ArrowRight size={15} color="#A1A1AA" />
            </div>
            <div className="model-option-sub">
              Stream from laptop webcams, USB cameras, or mobile front/rear cameras in real time.
            </div>
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div className="card-title">Recent Detections</div>
          <button type="button" className="btn btn-sm" onClick={() => onNavigate('analytics')}>
            View Full Analytics
          </button>
        </div>
        {recent.length === 0 ? (
          <p className="card-desc">No detections recorded yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Source</th>
                  <th>Model</th>
                  <th>Input File</th>
                  <th>Top Fruit</th>
                  <th>Confidence</th>
                  <th>Total Fruits</th>
                </tr>
              </thead>
              <tbody>
                {recent.slice(0, 6).map((row) => (
                  <tr key={row.id}>
                    <td style={{ textTransform: 'capitalize' }}>{row.input_type}</td>
                    <td>
                      <span className="badge badge-accent">{row.model_type.toUpperCase()}</span>
                    </td>
                    <td>{row.filename}</td>
                    <td>{row.top_fruit || '—'}</td>
                    <td>{Number(row.top_confidence).toFixed(1)}%</td>
                    <td>{row.total_fruits}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
