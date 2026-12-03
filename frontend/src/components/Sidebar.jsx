import React from 'react';
import {
  BarChart3,
  Camera,
  Image as ImageIcon,
  LayoutDashboard,
  ScanSearch,
  Settings,
  Video,
} from 'lucide-react';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'image', label: 'Image Detection', icon: ImageIcon },
  { id: 'video', label: 'Video Detection', icon: Video },
  { id: 'camera', label: 'Live Camera', icon: Camera },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'settings', label: 'Settings', icon: Settings },
];

export default function Sidebar({ activePage, onSelectPage, mobileOpen, onCloseMobile }) {
  return (
    <>
      {mobileOpen && <div className="sidebar-backdrop" onClick={onCloseMobile} />}
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`}>
        <div className="brand-block">
          <div className="brand-mark">
            <ScanSearch size={19} />
          </div>
          <div>
            <div className="brand-title">FRUITVISION AI</div>
            <div className="brand-subtitle">Intelligent Fruit Recognition</div>
          </div>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                className={`nav-item ${isActive ? 'active' : ''}`}
                onClick={() => {
                  onSelectPage(item.id);
                  onCloseMobile();
                }}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <span>Fruits-360 + YOLO</span>
          <span className="version-pill">BETA 0.1</span>
        </div>
      </aside>
    </>
  );
}
