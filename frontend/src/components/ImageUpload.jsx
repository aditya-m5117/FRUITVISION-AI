import React, { useRef, useState } from 'react';
import { Download, Image as ImageIcon, Play, RotateCcw, Upload } from 'lucide-react';
import { resolveMediaUrl } from '../api';

const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/jpg'];

export default function ImageUpload({
  selectedFile,
  previewUrl,
  result,
  isRunning,
  error,
  onSelectFile,
  onRunDetection,
  onReset,
}) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);
  const [localError, setLocalError] = useState('');

  const handleFiles = (files) => {
    const file = files?.[0];
    if (!file) return;
    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!ACCEPTED_TYPES.includes(file.type) && !['jpg', 'jpeg', 'png'].includes(ext)) {
      setLocalError('Unsupported file format. Please choose a JPG, JPEG, or PNG image.');
      return;
    }
    setLocalError('');
    onSelectFile(file);
  };

  const displaySrc = result?.annotated_image_base64 || previewUrl;

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div className="card-title">
          <ImageIcon size={17} color="#E8B931" />
          <span>Image Workspace</span>
        </div>
        {selectedFile && (
          <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {selectedFile.name} ({(selectedFile.size / 1024).toFixed(1)} KB)
          </span>
        )}
      </div>

      <div
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".jpg,.jpeg,.png,image/jpeg,image/png"
          style={{ display: 'none' }}
          onChange={(e) => handleFiles(e.target.files)}
        />
        <Upload size={24} color="#E8B931" style={{ marginBottom: 8 }} />
        <div style={{ fontSize: '0.9rem', fontWeight: 600 }}>
          Drag and drop a fruit image here, or click to browse
        </div>
        <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: 4 }}>
          Supports JPG, JPEG, and PNG files
        </div>
      </div>

      {(localError || error) && (
        <div className="notice notice-error">{localError || error}</div>
      )}

      <div className="media-stage">
        {displaySrc ? (
          <img src={displaySrc} alt="Fruit detection preview" />
        ) : (
          <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', padding: 24 }}>
            Uploaded image preview and annotated detections will appear here.
          </div>
        )}
      </div>

      <div className="controls-row">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!selectedFile || isRunning}
          onClick={onRunDetection}
        >
          <Play size={15} />
          <span>{isRunning ? 'Running Detection...' : 'Run Detection'}</span>
        </button>

        <button
          type="button"
          className="btn"
          onClick={() => inputRef.current?.click()}
          disabled={isRunning}
        >
          <Upload size={15} />
          <span>Browse Files</span>
        </button>

        {result?.download_url && (
          <a
            className="btn"
            href={resolveMediaUrl(result.download_url)}
            download={result.output_filename || 'fruitvision_annotated.jpg'}
          >
            <Download size={15} />
            <span>Download Annotated Image</span>
          </a>
        )}

        {selectedFile && (
          <button type="button" className="btn" onClick={onReset} disabled={isRunning}>
            <RotateCcw size={15} />
            <span>Clear</span>
          </button>
        )}
      </div>
    </div>
  );
}
