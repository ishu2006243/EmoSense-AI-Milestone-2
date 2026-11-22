import React from 'react';
import { Sparkles, Heart } from 'lucide-react';

export const Footer = () => {
  return (
    <footer className="footer">
      <div className="footer-content">
        <div className="footer-brand">
          <Sparkles size={18} style={{ color: 'var(--primary)' }} />
          <span>EmoSense AI — Personalized Well-Being Through AI-Powered Emotional Analysis</span>
        </div>
        <p className="footer-disclaimer">
          <strong>Important Notice:</strong> EmoSense AI uses computational linguistics and affective NLP for informational reflection and emotional wellness tracking. It does not diagnose, treat, or replace professional mental health or medical counseling.
        </p>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
          <span>© {new Date().getFullYear()} EmoSense AI. Crafted with</span>
          <Heart size={14} style={{ color: '#EF4444', fill: '#EF4444' }} />
          <span>for mindful self-awareness.</span>
        </div>
      </div>
    </footer>
  );
};

export default Footer;
