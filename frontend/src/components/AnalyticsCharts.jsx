import React from 'react';
import { resolveMediaUrl } from '../api';

function LineChartSvg({ seriesA, seriesB, labelA, labelB, colorA, colorB, title, yMax = 1 }) {
  const width = 520;
  const height = 210;
  const pad = { top: 18, right: 16, bottom: 28, left: 42 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const n = Math.max(seriesA?.length || 0, seriesB?.length || 0);
  if (n === 0) {
    return (
      <div style={{ color: 'var(--text-muted)', fontSize: '0.82rem', padding: 20 }}>
        No training history available yet.
      </div>
    );
  }

  const maxVal = Math.max(
    yMax,
    ...(seriesA || [0]),
    ...(seriesB || [0])
  );

  const buildPath = (arr) => {
    if (!arr || arr.length === 0) return '';
    return arr
      .map((val, idx) => {
        const x = pad.left + (n === 1 ? innerW / 2 : (idx / (n - 1)) * innerW);
        const y = pad.top + innerH - (val / maxVal) * innerH;
        return `${idx === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <div className="card">
      <div className="card-header" style={{ marginBottom: 10 }}>
        <div className="card-title">{title}</div>
        <div className="controls-row" style={{ fontSize: '0.75rem' }}>
          <span style={{ color: colorA }}>● {labelA}</span>
          <span style={{ color: colorB }}>● {labelB}</span>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const y = pad.top + innerH * (1 - t);
          return (
            <g key={t}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={y}
                y2={y}
                stroke="#232331"
                strokeDasharray="3 3"
              />
              <text
                x={pad.left - 6}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="#71717A"
              >
                {(maxVal * t).toFixed(maxVal <= 1.2 ? 2 : 1)}
              </text>
            </g>
          );
        })}

        <path d={buildPath(seriesA)} fill="none" stroke={colorA} strokeWidth="2.4" />
        <path d={buildPath(seriesB)} fill="none" stroke={colorB} strokeWidth="2.4" />

        <text x={width / 2} y={height - 4} textAnchor="middle" fontSize="10" fill="#71717A">
          Epochs (1 - {n})
        </text>
      </svg>
    </div>
  );
}

export default function AnalyticsCharts({ analytics }) {
  const distribution = analytics?.fruit_distribution || [];
  const maxCount = Math.max(1, ...distribution.map((d) => d.count));
  const cnnHistory = analytics?.cnn_metrics?.history;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="card">
        <div className="card-header">
          <div className="card-title">Fruit-Wise Detection Distribution</div>
          <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
            Top recognized classes across saved sessions
          </span>
        </div>

        {distribution.length === 0 ? (
          <p className="card-desc">
            No detections logged yet. Run image, video, or live camera detections to populate this chart.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {distribution.map((item) => {
              const pct = Math.round((item.count / maxCount) * 100);
              return (
                <div key={item.fruit} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                    <span>{item.fruit}</span>
                    <span style={{ color: 'var(--accent)', fontWeight: 600 }}>{item.count}</span>
                  </div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {cnnHistory && (
        <div className="two-col-grid">
          <LineChartSvg
            title="CNN Training & Validation Accuracy"
            seriesA={cnnHistory.accuracy}
            seriesB={cnnHistory.val_accuracy}
            labelA="Train Accuracy"
            labelB="Val Accuracy"
            colorA="#E8B931"
            colorB="#60A5FA"
            yMax={1}
          />
          <LineChartSvg
            title="CNN Training & Validation Loss"
            seriesA={cnnHistory.loss}
            seriesB={cnnHistory.val_loss}
            labelA="Train Loss"
            labelB="Val Loss"
            colorA="#E8B931"
            colorB="#F87171"
            yMax={0.5}
          />
        </div>
      )}

      {(analytics?.cnn_metrics?.training_plot_url ||
        analytics?.cnn_metrics?.confusion_matrix_url) && (
        <div className="two-col-grid">
          {analytics.cnn_metrics.training_plot_url && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">Saved CNN Training Graphs</div>
              </div>
              <img
                src={resolveMediaUrl(analytics.cnn_metrics.training_plot_url)}
                alt="CNN training accuracy and loss"
                style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-subtle)' }}
              />
            </div>
          )}

          {analytics.cnn_metrics.confusion_matrix_url && (
            <div className="card">
              <div className="card-header">
                <div className="card-title">Fruits-360 Test Confusion Matrix</div>
              </div>
              <img
                src={resolveMediaUrl(analytics.cnn_metrics.confusion_matrix_url)}
                alt="CNN test confusion matrix"
                style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border-subtle)' }}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
}
