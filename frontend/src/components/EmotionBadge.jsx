import React from 'react';
import { Smile, Frown, Flame, ShieldAlert, Sparkles, MinusCircle } from 'lucide-react';

const EMOTION_CONFIG = {
  happiness: {
    label: 'Happiness',
    color: '#059669',
    bg: '#ECFDF5',
    border: '#A7F3D0',
    icon: Smile
  },
  sadness: {
    label: 'Sadness',
    color: '#2563EB',
    bg: '#EFF6FF',
    border: '#BFDBFE',
    icon: Frown
  },
  anger: {
    label: 'Anger',
    color: '#DC2626',
    bg: '#FEF2F2',
    border: '#FECACA',
    icon: Flame
  },
  fear: {
    label: 'Fear / Anxiety',
    color: '#7C3AED',
    bg: '#F5F3FF',
    border: '#DDD6FE',
    icon: ShieldAlert
  },
  surprise: {
    label: 'Surprise',
    color: '#D97706',
    bg: '#FFFBEB',
    border: '#FDE68A',
    icon: Sparkles
  },
  neutral: {
    label: 'Neutral',
    color: '#4B5563',
    bg: '#F3F4F6',
    border: '#E5E7EB',
    icon: MinusCircle
  }
};

export const EmotionBadge = ({ emotion = 'neutral', score, showIcon = true, size = 'md' }) => {
  const normKey = (emotion || 'neutral').toLowerCase();
  const config = EMOTION_CONFIG[normKey] || EMOTION_CONFIG.neutral;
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
      {showIcon && <IconComponent size={sizeStyles.iconSize} />}
      <span>{config.label}</span>
      {typeof score === 'number' && (
        <span style={{ opacity: 0.8, fontWeight: 700, marginLeft: '0.25rem' }}>
          {(score * 100).toFixed(0)}%
        </span>
      )}
    </span>
  );
};

export default EmotionBadge;
