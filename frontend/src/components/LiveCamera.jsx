import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, RefreshCw, Square, SwitchCamera, Video } from 'lucide-react';
import { detectCameraFrame } from '../api';

export default function LiveCamera({
  selectedModel,
  confidenceThreshold,
  cameraIntervalMs,
  onMetricsUpdate,
  onResultUpdate,
}) {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const inFlightRef = useRef(false);
  const lastSavedAtRef = useRef(0);
  const frameTimesRef = useRef([]);

  const [devices, setDevices] = useState([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState('');
  const [facingMode, setFacingMode] = useState('environment');
  const [cameraActive, setCameraActive] = useState(false);
  const [detecting, setDetecting] = useState(false);
  const [error, setError] = useState('');
  const [fps, setFps] = useState(0);

  const stopDetectionLoop = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    inFlightRef.current = false;
    setDetecting(false);
  }, []);

  const clearOverlay = useCallback(() => {
    const canvas = overlayRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const stopCamera = useCallback(() => {
    stopDetectionLoop();
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    clearOverlay();
    setCameraActive(false);
    setFps(0);
  }, [clearOverlay, stopDetectionLoop]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const all = await navigator.mediaDevices.enumerateDevices();
    const cams = all.filter((d) => d.kind === 'videoinput');
    setDevices(cams);
    if (cams.length > 0) {
      setSelectedDeviceId((prev) => prev || cams[0].deviceId);
    }
  }, []);

  const startCamera = useCallback(
    async (overrideDeviceId = null, overrideFacing = null) => {
      setError('');
      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          'Browser camera API (getUserMedia) is unavailable. On mobile devices, ensure the page is served over HTTPS or localhost.'
        );
        return false;
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }

      const devId = overrideDeviceId ?? selectedDeviceId;
      const facing = overrideFacing ?? facingMode;

      const videoConstraint = devId
        ? { deviceId: { exact: devId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { facingMode: { ideal: facing }, width: { ideal: 1280 }, height: { ideal: 720 } };

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraint,
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setCameraActive(true);
        await refreshDevices();
        return true;
      } catch (err) {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          setError('Camera permission was denied. Please grant camera access in browser settings.');
        } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
          setError('No camera device was found on this system.');
        } else {
          setError(`Unable to access camera: ${err.message || err.name}`);
        }
        setCameraActive(false);
        return false;
      }
    },
    [facingMode, refreshDevices, selectedDeviceId]
  );

  const drawOverlay = useCallback((result) => {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas) return;

    const rect = video.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const vw = result.image_width || video.videoWidth;
    const vh = result.image_height || video.videoHeight;
    if (!vw || !vh) return;

    const scale = Math.min(canvas.width / vw, canvas.height / vh);
    const drawnW = vw * scale;
    const drawnH = vh * scale;
    const offsetX = (canvas.width - drawnW) / 2;
    const offsetY = (canvas.height - drawnH) / 2;

    if (result.mode === 'yolo' && Array.isArray(result.detections)) {
      ctx.lineWidth = 2.5;
      ctx.font = '600 13px Inter, sans-serif';
      result.detections.forEach((det) => {
        const [x1, y1, x2, y2] = det.bbox;
        const dx = offsetX + x1 * scale;
        const dy = offsetY + y1 * scale;
        const dw = (x2 - x1) * scale;
        const dh = (y2 - y1) * scale;

        ctx.strokeStyle = '#E8B931';
        ctx.strokeRect(dx, dy, dw, dh);

        const label = `${det.class_name} ${det.confidence.toFixed(1)}%`;
        const tw = ctx.measureText(label).width + 12;
        const labelY = Math.max(0, dy - 24);
        ctx.fillStyle = '#E8B931';
        ctx.fillRect(dx, labelY, tw, 22);
        ctx.fillStyle = '#09090D';
        ctx.fillText(label, dx + 6, labelY + 15);
      });
    } else if (result.predicted_class) {
      const text = `CNN: ${result.predicted_class} (${Number(result.confidence || 0).toFixed(1)}%)`;
      ctx.font = '600 14px Inter, sans-serif';
      const tw = ctx.measureText(text).width + 20;
      ctx.fillStyle = 'rgba(9, 9, 13, 0.82)';
      ctx.fillRect(offsetX + 12, offsetY + 12, tw, 32);
      ctx.strokeStyle = '#E8B931';
      ctx.strokeRect(offsetX + 12, offsetY + 12, tw, 32);
      ctx.fillStyle = '#E8B931';
      ctx.fillText(text, offsetX + 22, offsetY + 33);
    }
  }, []);

  const sendFrame = useCallback(async () => {
    const video = videoRef.current;
    if (!video || !streamRef.current || inFlightRef.current || video.readyState < 2) {
      return;
    }

    inFlightRef.current = true;
    try {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement('canvas');
      }
      const capCanvas = captureCanvasRef.current;
      const targetW = Math.min(640, video.videoWidth || 640);
      const ratio = (video.videoHeight || 480) / (video.videoWidth || 640);
      capCanvas.width = targetW;
      capCanvas.height = Math.max(1, Math.round(targetW * ratio));

      const ctx = capCanvas.getContext('2d');
      ctx.drawImage(video, 0, 0, capCanvas.width, capCanvas.height);

      const blob = await new Promise((resolve) =>
        capCanvas.toBlob(resolve, 'image/jpeg', 0.82)
      );
      if (!blob) return;

      const now = Date.now();
      const shouldRecord = now - lastSavedAtRef.current > 5000;
      const res = await detectCameraFrame({
        blob,
        modelType: selectedModel,
        confidenceThreshold,
        recordHistory: shouldRecord,
      });

      if (shouldRecord && res.total_fruits > 0) {
        lastSavedAtRef.current = now;
      }

      frameTimesRef.current.push(now);
      frameTimesRef.current = frameTimesRef.current.filter((t) => now - t <= 3000);
      const currentFps =
        frameTimesRef.current.length > 1
          ? Number(
              (
                ((frameTimesRef.current.length - 1) * 1000) /
                (now - frameTimesRef.current[0])
              ).toFixed(1)
            )
          : 1.0;

      setFps(currentFps);
      drawOverlay(res);
      onResultUpdate(res);
      onMetricsUpdate((prev) => ({
        frames: prev.frames + 1,
        fps: currentFps,
        latencyMs: res.inference_ms,
      }));
    } catch (err) {
      setError(err.message || 'Failed to run inference on camera frame.');
      stopDetectionLoop();
    } finally {
      inFlightRef.current = false;
    }
  }, [
    confidenceThreshold,
    drawOverlay,
    onMetricsUpdate,
    onResultUpdate,
    selectedModel,
    stopDetectionLoop,
  ]);

  const handleStartDetection = async () => {
    setError('');
    if (!cameraActive) {
      const ok = await startCamera();
      if (!ok) return;
    }
    if (timerRef.current) clearInterval(timerRef.current);
    setDetecting(true);
    sendFrame();
    timerRef.current = setInterval(sendFrame, Math.max(200, cameraIntervalMs));
  };

  const handleSwitchFacing = async () => {
    const nextFacing = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(nextFacing);
    setSelectedDeviceId('');
    if (cameraActive) {
      await startCamera('', nextFacing);
    }
  };

  const stopCameraRef = useRef(stopCamera);
  stopCameraRef.current = stopCamera;

  useEffect(() => {
    refreshDevices();
    return () => {
      stopCameraRef.current();
    };
  }, [refreshDevices]);

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="card-header" style={{ marginBottom: 0 }}>
        <div className="card-title">
          <Camera size={17} color="#E8B931" />
          <span>Browser Live Camera Stream</span>
        </div>
        <div className="controls-row">
          <span className="badge badge-accent">{fps.toFixed(1)} FPS</span>
          <span className={`badge ${detecting ? 'badge-success' : 'badge-info'}`}>
            {detecting ? 'Detecting' : cameraActive ? 'Camera Ready' : 'Idle'}
          </span>
        </div>
      </div>

      <div className="controls-row" style={{ justifyContent: 'space-between' }}>
        <div className="controls-row" style={{ flex: 1 }}>
          <select
            className="select-input"
            value={selectedDeviceId}
            onChange={async (e) => {
              const id = e.target.value;
              setSelectedDeviceId(id);
              if (cameraActive) await startCamera(id);
            }}
            style={{ minWidth: 210, flex: 1, maxWidth: 340 }}
          >
            {devices.length === 0 ? (
              <option value="">Default Browser Camera</option>
            ) : (
              devices.map((dev, idx) => (
                <option key={dev.deviceId || idx} value={dev.deviceId}>
                  {dev.label || `Camera ${idx + 1}`}
                </option>
              ))
            )}
          </select>

          <button type="button" className="btn btn-sm" onClick={handleSwitchFacing}>
            <SwitchCamera size={15} />
            <span>{facingMode === 'environment' ? 'Rear Mode' : 'Front Mode'}</span>
          </button>

          <button type="button" className="btn btn-sm" onClick={refreshDevices}>
            <RefreshCw size={14} />
          </button>
        </div>
      </div>

      {error && <div className="notice notice-error">{error}</div>}

      <div className="media-stage">
        <video ref={videoRef} playsInline muted autoPlay />
        <canvas ref={overlayRef} className="camera-canvas-overlay" />
        {!cameraActive && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: 'var(--text-muted)',
              fontSize: '0.86rem',
              padding: 24,
              textAlign: 'center',
            }}
          >
            Click &ldquo;Start Detection&rdquo; or &ldquo;Open Camera&rdquo; to request browser camera permission.
          </div>
        )}
      </div>

      <div className="controls-row">
        {!cameraActive && (
          <button type="button" className="btn" onClick={() => startCamera()}>
            <Video size={15} />
            <span>Open Camera</span>
          </button>
        )}

        <button
          type="button"
          className="btn btn-primary"
          disabled={detecting}
          onClick={handleStartDetection}
        >
          <Camera size={15} />
          <span>Start Detection</span>
        </button>

        <button
          type="button"
          className="btn btn-danger"
          disabled={!cameraActive && !detecting}
          onClick={stopCamera}
        >
          <Square size={15} />
          <span>Stop Detection</span>
        </button>
      </div>
    </div>
  );
}
