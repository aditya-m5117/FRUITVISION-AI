import React, { useEffect, useRef, useState } from 'react';
import { Award, Film, Layers, Scan } from 'lucide-react';
import {
  fetchVideoJobStatus,
  startVideoDetection,
  stopVideoDetection,
} from '../api';
import DetectionResults from '../components/DetectionResults';
import ModelSelector from '../components/ModelSelector';
import StatCard from '../components/StatCard';
import VideoUpload from '../components/VideoUpload';

export default function VideoDetection({
  selectedModel,
  onModelChange,
  modelStatus,
  confidenceThreshold,
  defaultFrameInterval,
  onDetectionComplete,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [frameInterval, setFrameInterval] = useState(defaultFrameInterval || 5);
  const [job, setJob] = useState(null);
  const [error, setError] = useState('');
  const pollRef = useRef(null);

  useEffect(() => {
    setFrameInterval(defaultFrameInterval || 5);
  }, [defaultFrameInterval]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, [previewUrl]);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const handleSelectFile = (file) => {
    stopPolling();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setJob(null);
    setError('');
  };

  const startPolling = (jobId) => {
    stopPolling();
    pollRef.current = setInterval(async () => {
      try {
        const status = await fetchVideoJobStatus(jobId);
        setJob(status);
        if (status.status !== 'processing') {
          stopPolling();
          onDetectionComplete?.();
        }
      } catch (err) {
        stopPolling();
        setError(err.message || 'Failed to poll video status.');
      }
    }, 450);
  };

  const handleStartProcessing = async () => {
    if (!selectedFile) return;
    setError('');
    try {
      const started = await startVideoDetection({
        file: selectedFile,
        modelType: selectedModel,
        confidenceThreshold,
        frameInterval,
      });
      setJob(started);
      startPolling(started.job_id);
    } catch (err) {
      setError(err.message || 'Could not start video processing.');
    }
  };

  const handleStopProcessing = async () => {
    if (!job?.job_id) return;
    try {
      const updated = await stopVideoDetection(job.job_id);
      setJob(updated);
    } catch (err) {
      setError(err.message || 'Failed to stop video job.');
    }
  };

  const resultView = job
    ? {
        mode: job.model_type,
        predicted_class: job.top_fruit,
        confidence: job.current_confidence,
        total_fruits: job.total_fruits,
        fruit_counts: job.fruit_counts,
      }
    : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="stats-grid">
        <StatCard
          label="Total Fruits Detected"
          value={job ? job.total_fruits : 0}
          icon={Scan}
        />
        <StatCard
          label="Unique Fruit Classes"
          value={job ? Object.keys(job.fruit_counts || {}).length : 0}
          icon={Layers}
        />
        <StatCard
          label="Current Confidence"
          value={job ? `${Number(job.current_confidence || 0).toFixed(1)}%` : '—'}
          icon={Award}
        />
        <StatCard
          label="Frames Processed"
          value={job ? `${job.frames_processed}/${job.total_frames || '?'}` : '0'}
          hint={job ? `${job.frames_inferred} AI-sampled frames` : 'Frame-sampled OpenCV'}
          icon={Film}
        />
      </div>

      <ModelSelector
        selectedModel={selectedModel}
        onChange={onModelChange}
        modelStatus={modelStatus}
        disabled={job?.status === 'processing'}
      />

      <div className="workspace-grid">
        <VideoUpload
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          job={job}
          frameInterval={frameInterval}
          onFrameIntervalChange={setFrameInterval}
          onSelectFile={handleSelectFile}
          onStartProcessing={handleStartProcessing}
          onStopProcessing={handleStopProcessing}
          error={error}
        />
        <DetectionResults result={resultView} modelType={selectedModel} />
      </div>
    </div>
  );
}
