import React from 'react';

export const StatCard = ({ title, value, subtitle, icon: Icon, color = '#6C5FA7', bg = '#F1EDFA' }) => {
  return (
    <div className="stat-card">
      {Icon && (
        <div className="stat-icon" style={{ backgroundColor: bg, color: color }}>
          <Icon size={24} />
        </div>
      )}
      <div className="stat-info">
        <h4>{title}</h4>
        <div className="stat-value">{value}</div>
        {subtitle && <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>{subtitle}</p>}
      </div>
    </div>
  );
};

export default StatCard;
