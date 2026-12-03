import React from 'react';
import { Cpu, Menu, RefreshCw } from 'lucide-react';

const PAGE_TITLES = {
  overview: 'Overview',
  image: 'Image Detection',
  video: 'Video Detection',
  camera: 'Live Camera Detection',
  analytics: 'Analytics & Training',
  settings: 'Settings',
};

export default function Header({
  activePage,
  selectedModel,
  modelStatus,
  loadingStatus,
  onRefreshStatus,
  onOpenMobileMenu,
}) {
  const systemOnline = Boolean(modelStatus?.system_status === 'online');
  const cnnReady = Boolean(modelStatus?.cnn?.available);
  const yoloReady = Boolean(modelStatus?.yolo?.available);

  const activeModeLabel =
    selectedModel === 'yolo' ? 'YOLO Object Detection' : 'CNN Classification';

  return (
    <header className="topbar">
      <div className="topbar-left">
        <button
          type="button"
          className="mobile-menu-btn"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation"
        >
          <Menu size={18} />
        </button>
        <div>
          <div className="topbar-title">{PAGE_TITLES[activePage] || 'Dashboard'}</div>
          <div className="topbar-subtitle">
            FRUITVISION AI · Intelligent Fruit Recognition System · BETA 0.1
          </div>
        </div>
      </div>

      <div className="topbar-badges">
        <span className="status-pill">
          <Cpu size={13} color="#E8B931" />
          <span>Mode: {activeModeLabel}</span>
        </span>

        <span className="status-pill">
          <span className={`status-dot ${systemOnline ? 'ok' : 'err'}`} />
          <span>System: {systemOnline ? 'Online' : 'Offline'}</span>
        </span>

        <span className="status-pill">
          <span className={`status-dot ${cnnReady ? 'ok' : 'warn'}`} />
          <span>CNN: {cnnReady ? 'Ready' : 'Not Trained'}</span>
        </span>

        <span className="status-pill">
          <span className={`status-dot ${yoloReady ? 'ok' : 'warn'}`} />
          <span>YOLO: {yoloReady ? 'Ready' : 'Weights Missing'}</span>
        </span>

        <button
          type="button"
          className="btn btn-sm"
          onClick={onRefreshStatus}
          disabled={loadingStatus}
          title="Refresh model and system status"
        >
          <RefreshCw size={13} />
          <span>Sync</span>
        </button>
      </div>
    </header>
  );
}
