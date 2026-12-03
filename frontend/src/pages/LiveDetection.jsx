import React, { useState } from 'react';
import { Award, Film, Layers, Scan } from 'lucide-react';
import DetectionResults from '../components/DetectionResults';
import LiveCamera from '../components/LiveCamera';
import ModelSelector from '../components/ModelSelector';
import StatCard from '../components/StatCard';

export default function LiveDetection({
  selectedModel,
  onModelChange,
  modelStatus,
  confidenceThreshold,
  cameraIntervalMs,
}) {
  const [result, setResult] = useState(null);
  const [metrics, setMetrics] = useState({ frames: 0, fps: 0, latencyMs: 0 });

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="stats-grid">
        <StatCard
          label="Total Fruits Detected"
          value={result ? result.total_fruits : 0}
          hint="In current live frame"
          icon={Scan}
        />
        <StatCard
          label="Unique Fruit Classes"
          value={result ? Object.keys(result.fruit_counts || {}).length : 0}
          icon={Layers}
        />
        <StatCard
          label="Current Confidence"
          value={result ? `${Number(result.confidence || 0).toFixed(1)}%` : '—'}
          hint={metrics.latencyMs ? `${metrics.latencyMs} ms inference` : 'Waiting for stream'}
          icon={Award}
        />
        <StatCard
          label="Frames Processed"
          value={metrics.frames}
          hint={`${metrics.fps.toFixed(1)} FPS`}
          icon={Film}
        />
      </div>

      <ModelSelector
        selectedModel={selectedModel}
        onChange={onModelChange}
        modelStatus={modelStatus}
      />

      <div className="workspace-grid">
        <LiveCamera
          selectedModel={selectedModel}
          confidenceThreshold={confidenceThreshold}
          cameraIntervalMs={cameraIntervalMs}
          onMetricsUpdate={setMetrics}
          onResultUpdate={setResult}
        />
        <DetectionResults result={result} modelType={selectedModel} />
      </div>
    </div>
  );
}
