import React from 'react';
import { Loader2 } from 'lucide-react';

export const LoadingSpinner = ({ text = 'Analyzing emotional tone...', size = 28 }) => {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', padding: '3rem 1rem', gap: '1rem' }}>
      <Loader2 size={size} className="animate-spin" style={{ color: 'var(--primary)' }} />
      {text && <p style={{ fontSize: '0.95rem', color: 'var(--text-secondary)', fontWeight: 500 }}>{text}</p>}
    </div>
  );
};

export default LoadingSpinner;
