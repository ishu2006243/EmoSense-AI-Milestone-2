import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { PenTool, Sparkles, AlertCircle, RefreshCw, CheckCircle2 } from 'lucide-react';
import { api } from '../services/api';

const STARTER_PROMPTS = [
  "I achieved a huge milestone today and I feel proud, but I'm worried about what comes next.",
  "I've been feeling so overwhelmed with assignments and feel like I have no time to breathe.",
  "Today was quiet and peaceful. I spent an hour reading in the park and felt really centered.",
  "I had an argument with a friend earlier and I feel frustrated, hurt, and misunderstood."
];

export const AnalyzePage = () => {
  const [text, setText] = useState('');
  const [consent, setConsent] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [error, setError] = useState('');
  const navigate = useNavigate();

  const charCount = text.length;
  const maxChars = 5000;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    if (!consent) {
      setError('Please provide your consent before analyzing your text.');
      return;
    }

    const cleaned = text.trim();
    if (!cleaned) {
      setError('Please enter some text before analyzing.');
      return;
    }
    if (cleaned.length < 2) {
      setError('Please provide at least 2 characters.');
      return;
    }
    try {
      setIsSubmitting(true);
      const result = await api.analyze({ text: cleaned, consent });
      // Navigate to results page with ID and state
      navigate(`/results/${result.id}`, { state: { analysisData: result } });
    } catch (err) {
      setError(err.message || 'Analysis could not be completed. Please try again.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleUsePrompt = (prompt) => {
    setText(prompt);
    setError('');
  };

  return (
    <div style={{ maxWidth: '850px', margin: '0 auto' }}>
      <div style={{ textAlign: 'center', marginBottom: '2.5rem' }}>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem', color: 'var(--primary)', fontWeight: 600, fontSize: '0.9rem', marginBottom: '0.5rem' }}>
          <Sparkles size={16} /> AI-Powered Affective Intelligence
        </div>
        <h1 style={{ fontSize: '2.4rem', marginBottom: '0.75rem' }}>Analyze Emotional Tone</h1>
        <p style={{ color: 'var(--text-secondary)', maxWidth: '600px', margin: '0 auto', fontSize: '1.05rem' }}>
          Enter a journal reflection, email draft, personal note, or thought. EmoSense AI will decompose the emotional tones, sentiment valence, and generate tailored well-being exercises.
        </p>
      </div>

      <div className="glass-card">
        {error && (
          <div className="alert-error">
            <AlertCircle size={18} />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit}>
          <div className="form-group" style={{ marginBottom: '1rem' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem' }}>
              <label className="form-label" htmlFor="analysis-input" style={{ fontSize: '0.95rem' }}>
                Your Thoughts or Reflection
              </label>
              <span style={{ fontSize: '0.82rem', color: charCount > maxChars ? '#EF4444' : 'var(--text-muted)' }}>
                {charCount} / {maxChars} characters
              </span>
            </div>

            <textarea
              id="analysis-input"
              className="form-textarea"
              style={{ minHeight: '180px', fontSize: '1rem' }}
              placeholder="What happened today? How are you feeling in your body and mind? Express yourself freely..."
              value={text}
              onChange={(e) => setText(e.target.value)}
              maxLength={maxChars}
              disabled={isSubmitting}
              required
            />
          </div>

          <label style={{ display: 'flex', alignItems: 'flex-start', gap: '0.65rem', margin: '1.1rem 0', color: 'var(--text-secondary)', fontSize: '0.88rem', lineHeight: 1.5 }}>
            <input
              type="checkbox"
              checked={consent}
              onChange={(event) => setConsent(event.target.checked)}
              disabled={isSubmitting}
              style={{ marginTop: '0.2rem', accentColor: 'var(--primary)' }}
            />
            <span>I agree to have this text analyzed and saved in my private history. I can delete saved analyses later. This is an automated estimate, not a medical assessment.</span>
          </label>

          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
            <button
              type="button"
              onClick={() => setText('')}
              className="btn-outline"
              style={{ padding: '0.6rem 1.2rem', fontSize: '0.88rem' }}
              disabled={isSubmitting || !text}
            >
              <RefreshCw size={14} /> Clear
            </button>

            <button
              type="submit"
              className="btn-primary"
              style={{ padding: '0.85rem 2.2rem', fontSize: '1rem' }}
              disabled={isSubmitting || !text.trim()}
            >
              {isSubmitting ? (
                <>
                  <div className="animate-spin" style={{ display: 'inline-block' }}>⟳</div>
                  <span>Decomposing Emotion...</span>
                </>
              ) : (
                <>
                  <PenTool size={18} />
                  <span>Analyze Emotional Tone</span>
                </>
              )}
            </button>
          </div>
        </form>

        {/* Starter Prompts Box */}
        <div style={{ marginTop: '2.5rem', paddingTop: '1.75rem', borderTop: '1px solid var(--lavender-border)' }}>
          <div style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '0.85rem' }}>
            Looking for inspiration? Click any reflection starter:
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            {STARTER_PROMPTS.map((prompt, index) => (
              <button
                key={index}
                type="button"
                onClick={() => handleUsePrompt(prompt)}
                style={{
                  textAlign: 'left',
                  background: 'var(--lavender-soft)',
                  border: '1px solid var(--lavender-border)',
                  borderRadius: 'var(--radius-sm)',
                  padding: '0.65rem 0.95rem',
                  fontSize: '0.88rem',
                  color: 'var(--text-main)',
                  cursor: 'pointer',
                  transition: 'all var(--transition-fast)',
                }}
                onMouseOver={(e) => {
                  e.currentTarget.style.borderColor = 'var(--accent-lavender)';
                  e.currentTarget.style.background = 'var(--lavender-light)';
                }}
                onMouseOut={(e) => {
                  e.currentTarget.style.borderColor = 'var(--lavender-border)';
                  e.currentTarget.style.background = 'var(--lavender-soft)';
                }}
              >
                "{prompt}"
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export default AnalyzePage;
