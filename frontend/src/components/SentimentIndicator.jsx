import React from 'react';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';

const SENTIMENT_CONFIG = {
  positive: {
    label: 'Positive',
    color: '#059669',
    bg: '#ECFDF5',
    border: '#A7F3D0',
    icon: TrendingUp
  },
  negative: {
    label: 'Negative',
    color: '#DC2626',
    bg: '#FEF2F2',
    border: '#FECACA',
    icon: TrendingDown
  },
  neutral: {
    label: 'Neutral',
    color: '#4B5563',
    bg: '#F3F4F6',
    border: '#E5E7EB',
    icon: Minus
  }
};

export const SentimentIndicator = ({ sentiment = 'neutral', compound, size = 'md' }) => {
  const normKey = (sentiment || 'neutral').toLowerCase();
  const config = SENTIMENT_CONFIG[normKey] || SENTIMENT_CONFIG.neutral;
  const IconComponent = config.icon;

  const sizeStyles = {
    sm: { padding: '0.2rem 0.6rem', fontSize: '0.75rem', iconSize: 14 },
    md: { padding: '0.35rem 0.85rem', fontSize: '0.85rem', iconSize: 16 },
    lg: { padding: '0.5rem 1.25rem', fontSize: '1rem', iconSize: 20 }
  }[size] || { padding: '0.35rem 0.85rem', fontSize: '0.85rem', iconSize: 16 };

  return (
    <span
      className="badge"
      style={{
        backgroundColor: config.bg,
        color: config.color,
        border: `1px solid ${config.border}`,
        padding: sizeStyles.padding,
        fontSize: sizeStyles.fontSize,
      }}
    >
      <IconComponent size={sizeStyles.iconSize} />
      <span>{config.label}</span>
      {typeof compound === 'number' && (
        <span style={{ opacity: 0.85, fontWeight: 700, marginLeft: '0.25rem' }}>
          ({compound > 0 ? `+${compound.toFixed(2)}` : compound.toFixed(2)})
        </span>
      )}
    </span>
  );
};

export default SentimentIndicator;
