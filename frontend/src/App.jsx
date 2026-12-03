import React, { useCallback, useEffect, useState } from 'react';
import { fetchAnalytics, fetchModelsStatus } from './api';
import Header from './components/Header';
import Sidebar from './components/Sidebar';
import Analytics from './pages/Analytics';
import Dashboard from './pages/Dashboard';
import ImageDetection from './pages/ImageDetection';
import LiveDetection from './pages/LiveDetection';
import Settings from './pages/Settings';
import VideoDetection from './pages/VideoDetection';

export default function App() {
  const [activePage, setActivePage] = useState('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [selectedModel, setSelectedModel] = useState('cnn');
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.35);
  const [videoFrameInterval, setVideoFrameInterval] = useState(5);
  const [cameraIntervalMs, setCameraIntervalMs] = useState(500);

  const [modelStatus, setModelStatus] = useState(null);
  const [analytics, setAnalytics] = useState(null);
  const [loadingStatus, setLoadingStatus] = useState(false);
  const [backendError, setBackendError] = useState('');

  const loadAppData = useCallback(async () => {
    setLoadingStatus(true);
    try {
      const [statusData, analyticsData] = await Promise.all([
        fetchModelsStatus(),
        fetchAnalytics(),
      ]);
      setModelStatus(statusData);
      setAnalytics(analyticsData);
      setBackendError('');

      setSelectedModel((prev) => {
        if (prev === 'yolo' && !statusData?.yolo?.available && statusData?.cnn?.available) {
          return 'cnn';
        }
        if (prev === 'cnn' && !statusData?.cnn?.available && statusData?.yolo?.available) {
          return 'yolo';
        }
        return prev;
      });
    } catch (err) {
      setBackendError(
        err.message || 'Unable to connect to the FastAPI backend on port 8000.'
      );
    } finally {
      setLoadingStatus(false);
    }
  }, []);

  useEffect(() => {
    loadAppData();
  }, [loadAppData]);

  const handleModelChange = (nextMode) => {
    if (nextMode === 'yolo' && !modelStatus?.yolo?.available) return;
    if (nextMode === 'cnn' && !modelStatus?.cnn?.available) return;
    setSelectedModel(nextMode);
  };

  return (
    <div className="app-shell">
      <Sidebar
        activePage={activePage}
        onSelectPage={setActivePage}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="main-column">
        <Header
          activePage={activePage}
          selectedModel={selectedModel}
          modelStatus={modelStatus}
          loadingStatus={loadingStatus}
          onRefreshStatus={loadAppData}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <main className="content-area">
          {backendError && (
            <div className="notice notice-error">
              Backend connection issue: {backendError}
            </div>
          )}

          {activePage === 'overview' && (
            <Dashboard
              modelStatus={modelStatus}
              analytics={analytics}
              onNavigate={setActivePage}
            />
          )}

          {activePage === 'image' && (
            <ImageDetection
              selectedModel={selectedModel}
              onModelChange={handleModelChange}
              modelStatus={modelStatus}
              confidenceThreshold={confidenceThreshold}
              onDetectionComplete={loadAppData}
            />
          )}

          {activePage === 'video' && (
            <VideoDetection
              selectedModel={selectedModel}
              onModelChange={handleModelChange}
              modelStatus={modelStatus}
              confidenceThreshold={confidenceThreshold}
              defaultFrameInterval={videoFrameInterval}
              onDetectionComplete={loadAppData}
            />
          )}

          {activePage === 'camera' && (
            <LiveDetection
              selectedModel={selectedModel}
              onModelChange={handleModelChange}
              modelStatus={modelStatus}
              confidenceThreshold={confidenceThreshold}
              cameraIntervalMs={cameraIntervalMs}
            />
          )}

          {activePage === 'analytics' && (
            <Analytics analytics={analytics} onRefresh={loadAppData} />
          )}

          {activePage === 'settings' && (
            <Settings
              selectedModel={selectedModel}
              onModelChange={handleModelChange}
              modelStatus={modelStatus}
              confidenceThreshold={confidenceThreshold}
              onConfidenceChange={setConfidenceThreshold}
              videoFrameInterval={videoFrameInterval}
              onVideoFrameIntervalChange={setVideoFrameInterval}
              cameraIntervalMs={cameraIntervalMs}
              onCameraIntervalChange={setCameraIntervalMs}
            />
          )}
        </main>
      </div>
    </div>
  );
}
