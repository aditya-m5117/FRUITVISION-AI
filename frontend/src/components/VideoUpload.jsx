import React, { useRef, useState } from 'react';
import { Download, Pause, Play, Square, Upload, Video } from 'lucide-react';
import { resolveMediaUrl } from '../api';

const ACCEPTED_EXTS = ['mp4', 'avi', 'mov'];

export default function VideoUpload({
  selectedFile,
  previewUrl,
  job,
  frameInterval,
  onFrameIntervalChange,
  onSelectFile,
  onStartProcessing,
  onStopProcessing,
  error,
}) {
  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const [localError, setLocalError] = useState('');
  const [isPlaying, setIsPlaying] = useState(false);

  const isProcessing = job?.status === 'processing';
  const isCompleted = job?.status === 'completed' || job?.status === 'stopped';

  const handleFiles = (files) => {
    const file = files?.[0];
    if (!file) return;
    const ext = file.name.split('.').pop()?.toLowerCase();
    if (!ACCEPTED_EXTS.includes(ext)) {
      setLocalError('Unsupported video format. Allowed formats: MP4, AVI, MOV.');
      return;
    }
    setLocalError('');
    setIsPlaying(false);
    onSelectFile(file);
  };

  const togglePlayPause = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      vid.play().then(() => setIsPlaying(true)).catch(() => {});
    } else {
      vid.pause();
      setIsPlaying(false);
    }
  };

  const activeVideoSrc =
    isCompleted && job?.output_video_url
      ? resolveMediaUrl(job.output_video_url)
      : previewUrl;

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div className="card-title">
          <Video size={17} color="#E8B931" />
          <span>Video Workspace</span>
        </div>
        {selectedFile && (
          <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>
            {selectedFile.name} ({(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)
          </span>
        )}
      </div>

      <div className="controls-row" style={{ justifyContent: 'space-between' }}>
        <div className="controls-row">
          <input
            ref={inputRef}
            type="file"
            accept=".mp4,.avi,.mov,video/mp4,video/quicktime,video/x-msvideo"
            style={{ display: 'none' }}
            onChange={(e) => handleFiles(e.target.files)}
          />
          <button
            type="button"
            className="btn"
            onClick={() => inputRef.current?.click()}
            disabled={isProcessing}
          >
            <Upload size={15} />
            <span>Upload Video (MP4 / AVI / MOV)</span>
          </button>

          {activeVideoSrc && !isProcessing && (
            <button type="button" className="btn" onClick={togglePlayPause}>
              {isPlaying ? <Pause size={15} /> : <Play size={15} />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>
          )}
        </div>

        <label className="controls-row" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
          <span>Sample every</span>
          <input
            type="number"
            min={1}
            max={60}
            value={frameInterval}
            disabled={isProcessing}
            onChange={(e) => onFrameIntervalChange(Math.max(1, Number(e.target.value) || 1))}
            className="number-input"
            style={{ width: 68 }}
          />
          <span>frames</span>
        </label>
      </div>

      {(localError || error || job?.error) && (
        <div className="notice notice-error">{localError || error || job?.error}</div>
      )}

      <div className="media-stage">
        {isProcessing && job?.latest_preview_base64 ? (
          <img src={job.latest_preview_base64} alt="Live processed video frame" />
        ) : activeVideoSrc ? (
          <video
            ref={videoRef}
            key={activeVideoSrc}
            src={activeVideoSrc}
            controls
            playsInline
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onEnded={() => setIsPlaying(false)}
          />
        ) : (
          <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', padding: 24 }}>
            Upload an MP4, AVI, or MOV video to preview and run frame-by-frame detection.
          </div>
        )}
      </div>

      {job && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div className="controls-row" style={{ justifyContent: 'space-between', fontSize: '0.8rem' }}>
            <span>
              Status: <strong style={{ color: 'var(--accent)' }}>{job.status.toUpperCase()}</strong>
            </span>
            <span>
              Frames: <strong>{job.frames_processed}</strong> / {job.total_frames || '?'} ({job.progress}%)
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${job.progress || 0}%` }} />
          </div>
        </div>
      )}

      <div className="controls-row">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!selectedFile || isProcessing}
          onClick={onStartProcessing}
        >
          <Play size={15} />
          <span>{isProcessing ? 'Processing...' : 'Start Processing'}</span>
        </button>

        <button
          type="button"
          className="btn btn-danger"
          disabled={!isProcessing}
          onClick={onStopProcessing}
        >
          <Square size={15} />
          <span>Stop Processing</span>
        </button>

        {isCompleted && job?.download_url && (
          <a
            className="btn"
            href={resolveMediaUrl(job.download_url)}
            download={`fruitvision_processed_${job.job_id}`}
          >
            <Download size={15} />
            <span>Download Output Video</span>
          </a>
        )}
      </div>
    </div>
  );
}
