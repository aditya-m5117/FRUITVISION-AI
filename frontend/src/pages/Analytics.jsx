import React from 'react';
import { Award, Image as ImageIcon, RefreshCw, Scan, Trash2, Video } from 'lucide-react';
import { clearHistory } from '../api';
import AnalyticsCharts from '../components/AnalyticsCharts';
import StatCard from '../components/StatCard';

export default function Analytics({ analytics, onRefresh }) {
  const history = analytics?.recent_history || [];

  const handleClear = async () => {
    await clearHistory();
    onRefresh?.();
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="stats-grid">
        <StatCard
          label="Total Images Processed"
          value={analytics?.total_images_processed ?? 0}
          icon={ImageIcon}
        />
        <StatCard
          label="Total Videos Processed"
          value={analytics?.total_videos_processed ?? 0}
          icon={Video}
        />
        <StatCard
          label="Total Fruits Recognized"
          value={analytics?.total_fruits_recognized ?? 0}
          icon={Scan}
        />
        <StatCard
          label="Most Frequent Fruit"
          value={analytics?.most_frequent_fruit || '—'}
          hint={
            analytics?.cnn_metrics?.test_accuracy != null
              ? `CNN Test Acc: ${analytics.cnn_metrics.test_accuracy}%`
              : undefined
          }
          icon={Award}
        />
      </div>

      <AnalyticsCharts analytics={analytics} />

      <div className="card">
        <div className="card-header">
          <div className="card-title">Detection History (SQLite)</div>
          <div className="controls-row">
            <button type="button" className="btn btn-sm" onClick={onRefresh}>
              <RefreshCw size={14} />
              <span>Refresh</span>
            </button>
            {history.length > 0 && (
              <button type="button" className="btn btn-sm btn-danger" onClick={handleClear}>
                <Trash2 size={14} />
                <span>Clear History</span>
              </button>
            )}
          </div>
        </div>

        {history.length === 0 ? (
          <p className="card-desc">No detection history stored in SQLite yet.</p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Time (UTC)</th>
                  <th>Input Mode</th>
                  <th>Model</th>
                  <th>File</th>
                  <th>Top Fruit</th>
                  <th>Confidence</th>
                  <th>Count</th>
                  <th>Frames</th>
                </tr>
              </thead>
              <tbody>
                {history.map((row) => (
                  <tr key={row.id}>
                    <td>{new Date(row.created_at).toLocaleString()}</td>
                    <td style={{ textTransform: 'capitalize' }}>{row.input_type}</td>
                    <td>
                      <span className="badge badge-accent">{row.model_type.toUpperCase()}</span>
                    </td>
                    <td>{row.filename}</td>
                    <td>{row.top_fruit || '—'}</td>
                    <td>{Number(row.top_confidence).toFixed(1)}%</td>
                    <td>{row.total_fruits}</td>
                    <td>{row.frames_processed}</td>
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
