import React, { useEffect, useState } from 'react';
import { Award, Film, Layers, Scan } from 'lucide-react';
import { detectImage } from '../api';
import DetectionResults from '../components/DetectionResults';
import ImageUpload from '../components/ImageUpload';
import ModelSelector from '../components/ModelSelector';
import StatCard from '../components/StatCard';

export default function ImageDetection({
  selectedModel,
  onModelChange,
  modelStatus,
  confidenceThreshold,
  onDetectionComplete,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [result, setResult] = useState(null);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleSelectFile = (file) => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setResult(null);
    setError('');
  };

  const handleRun = async () => {
    if (!selectedFile) return;
    setIsRunning(true);
    setError('');
    try {
      const data = await detectImage({
        file: selectedFile,
        modelType: selectedModel,
        confidenceThreshold,
      });
      setResult(data);
      onDetectionComplete?.();
    } catch (err) {
      setError(err.message || 'Image detection failed.');
    } finally {
      setIsRunning(false);
    }
  };

  const handleReset = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setSelectedFile(null);
    setPreviewUrl('');
    setResult(null);
    setError('');
  };

  const uniqueClasses = result
    ? Object.keys(result.fruit_counts || {}).length
    : 0;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="stats-grid">
        <StatCard
          label="Total Fruits Detected"
          value={result ? result.total_fruits : 0}
          icon={Scan}
        />
        <StatCard
          label="Unique Fruit Classes"
          value={uniqueClasses}
          icon={Layers}
        />
        <StatCard
          label="Current Confidence"
          value={result ? `${Number(result.confidence || 0).toFixed(1)}%` : '—'}
          icon={Award}
        />
        <StatCard
          label="Frames Processed"
          value={result ? 1 : 0}
          icon={Film}
        />
      </div>

      <ModelSelector
        selectedModel={selectedModel}
        onChange={onModelChange}
        modelStatus={modelStatus}
        disabled={isRunning}
      />

      <div className="workspace-grid">
        <ImageUpload
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          result={result}
          isRunning={isRunning}
          error={error}
          onSelectFile={handleSelectFile}
          onRunDetection={handleRun}
          onReset={handleReset}
        />
        <DetectionResults result={result} modelType={selectedModel} />
      </div>
    </div>
  );
}
