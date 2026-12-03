import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { Sparkles, Brain, Compass, ShieldCheck, ArrowRight, HeartHandshake, Smile, BarChart3, Feather } from 'lucide-react';
import EmotionBadge from '../components/EmotionBadge';
import SentimentIndicator from '../components/SentimentIndicator';

export const LandingPage = () => {
  const [sampleText, setSampleText] = useState(
    "I was feeling overwhelmed and anxious by all my deadlines this morning, but taking a mindful walk helped me rediscover clarity and calm!"
  );

  return (
    <div>
      {/* Hero Section */}
      <section className="hero-section">
        <div className="hero-tagline-badge">
          <Sparkles size={16} />
          <span>Personalized Well-Being Through AI-Powered Emotional Analysis</span>
        </div>

        <h1 className="hero-title">
          Understand Your Emotions.<br />
          <span className="hero-highlight">Elevate Your Well-Being.</span>
        </h1>

        <p className="hero-subtitle">
          EmoSense AI converts your daily journal entries, reflections, and messages into actionable emotional intelligence, multi-dimensional sentiment scoring, and tailored self-care practices.
        </p>

        <div className="hero-cta">
          <Link to="/register" className="btn-primary" style={{ padding: '0.9rem 2.2rem', fontSize: '1.05rem' }}>
            Get Started Free <ArrowRight size={18} />
          </Link>
          <Link to="/login" className="btn-secondary" style={{ padding: '0.9rem 2rem', fontSize: '1.05rem' }}>
            Sign In to Dashboard
          </Link>
        </div>

        {/* Live Preview Demonstration Card */}
        <div className="preview-card">
          <div className="preview-header">
            <span style={{ fontSize: '0.85rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase' }}>
              Interactive Analysis Preview
            </span>
            <div className="preview-tags">
              <EmotionBadge emotion="happiness" score={0.68} size="sm" />
              <SentimentIndicator sentiment="positive" compound={0.72} size="sm" />
            </div>
          </div>

          <p style={{ fontStyle: 'italic', color: 'var(--text-secondary)', marginBottom: '1.25rem', lineHeight: '1.6' }}>
            "{sampleText}"
          </p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 200px), 1fr))', gap: '1rem', background: 'var(--lavender-soft)', padding: '1rem', borderRadius: 'var(--radius-md)' }}>
            <div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>KEY EMOTIONAL TONES</div>
              <div style={{ display: 'flex', gap: '0.4rem', marginTop: '0.35rem', flexWrap: 'wrap' }}>
                <EmotionBadge emotion="happiness" size="sm" />
                <EmotionBadge emotion="fear" score={0.22} size="sm" />
              </div>
            </div>
            <div>
              <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)', fontWeight: 600 }}>RECOMMENDED ACTIVITY</div>
              <div style={{ fontSize: '0.88rem', fontWeight: 600, color: 'var(--primary)', marginTop: '0.35rem' }}>
                Sensory Breathing & Savoring
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Features Grid */}
      <section style={{ maxWidth: '1100px', margin: '4rem auto', padding: '0 1.5rem' }}>
        <div style={{ textAlign: 'center', marginBottom: '2.5rem' }}>
          <h2 style={{ fontSize: '2.2rem', marginBottom: '0.75rem' }}>Designed for Emotional Clarity</h2>
          <p style={{ color: 'var(--text-secondary)', maxWidth: '600px', margin: '0 auto' }}>
            Empower your mental wellness journey with robust NLP algorithms and clinically inspired self-care recommendations.
          </p>
        </div>

        <div className="features-grid">
          <div className="feature-card">
            <div className="feature-icon-wrapper">
              <Brain size={26} />
            </div>
            <h3 style={{ fontSize: '1.2rem', marginBottom: '0.5rem' }}>Multi-Emotion Analysis</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
              Detects core affective states: happiness, sadness, anger, fear, surprise, and neutral, taking into account negation and linguistic intensity.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper">
              <BarChart3 size={26} />
            </div>
            <h3 style={{ fontSize: '1.2rem', marginBottom: '0.5rem' }}>NLTK VADER Sentiment</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
              Calculates precise positive, negative, neutral, and normalized compound valence scores for deep linguistic transparency.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper">
              <Compass size={26} />
            </div>
            <h3 style={{ fontSize: '1.2rem', marginBottom: '0.5rem' }}>Tailored Well-Being Steps</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
              Actionable micro-practices including 4-7-8 reset breathing, sensory grounding, cognitive reframing, and reflective journaling prompts.
            </p>
          </div>

          <div className="feature-card">
            <div className="feature-icon-wrapper">
              <ShieldCheck size={26} />
            </div>
            <h3 style={{ fontSize: '1.2rem', marginBottom: '0.5rem' }}>Privacy & Isolated Records</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
              Reflections are saved to your authenticated account history for later review, and you can delete saved analyses at any time.
            </p>
          </div>
        </div>
      </section>

      {/* How It Works */}
      <section style={{ background: 'var(--surface)', borderTop: '1px solid var(--lavender-border)', borderBottom: '1px solid var(--lavender-border)', padding: '4.5rem 1.5rem' }}>
        <div style={{ maxWidth: '1000px', margin: '0 auto', textAlign: 'center' }}>
          <h2 style={{ fontSize: '2.2rem', marginBottom: '0.75rem' }}>How EmoSense AI Works</h2>
          <p style={{ color: 'var(--text-secondary)', marginBottom: '3.5rem' }}>Three thoughtful steps from unstructured text to inner harmony</p>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(min(100%, 260px), 1fr))', gap: '2rem', textAlign: 'left' }}>
            <div style={{ padding: '1.5rem', borderLeft: '3px solid var(--primary)', background: 'var(--surface-alt)', borderRadius: '0 var(--radius-md) var(--radius-md) 0' }}>
              <div style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--accent-lavender)', marginBottom: '0.5rem' }}>01</div>
              <h4 style={{ fontSize: '1.15rem', marginBottom: '0.5rem' }}>Express Your Thoughts</h4>
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                Type or paste a journal entry, an unsent email, or reflections about a stressful or exhilarating event.
              </p>
            </div>

            <div style={{ padding: '1.5rem', borderLeft: '3px solid var(--primary-light)', background: 'var(--surface-alt)', borderRadius: '0 var(--radius-md) var(--radius-md) 0' }}>
              <div style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--accent-lavender)', marginBottom: '0.5rem' }}>02</div>
              <h4 style={{ fontSize: '1.15rem', marginBottom: '0.5rem' }}>AI Emotion Processing</h4>
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                Natural Language Processing cleans, lemmatizes, and scores subtle affective cues and sentiment polarities in milliseconds.
              </p>
            </div>

            <div style={{ padding: '1.5rem', borderLeft: '3px solid var(--accent-lavender)', background: 'var(--surface-alt)', borderRadius: '0 var(--radius-md) var(--radius-md) 0' }}>
              <div style={{ fontSize: '1.6rem', fontWeight: 800, color: 'var(--accent-lavender)', marginBottom: '0.5rem' }}>03</div>
              <h4 style={{ fontSize: '1.15rem', marginBottom: '0.5rem' }}>Receive Supportive Guidance</h4>
              <p style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                Explore tailored activities, mindful breathing exercises, and journaling questions curated specifically for your detected state.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* Bottom CTA */}
      <section style={{ maxWidth: '800px', margin: '5rem auto', textAlign: 'center', padding: '0 1.5rem' }}>
        <div className="glass-card" style={{ padding: '3rem 2rem', background: 'linear-gradient(135deg, rgba(235, 229, 248, 0.7) 0%, rgba(255, 255, 255, 0.9) 100%)' }}>
          <Feather size={36} style={{ color: 'var(--primary)', marginBottom: '1rem' }} />
          <h2 style={{ fontSize: '2rem', marginBottom: '1rem' }}>Begin Your Journey of Mindful Reflection</h2>
          <p style={{ color: 'var(--text-secondary)', marginBottom: '2rem', maxWidth: '550px', margin: '0 auto 2rem' }}>
            Join students and lifelong learners who use EmoSense AI to navigate emotions with clarity, calm, and confidence.
          </p>
          <Link to="/register" className="btn-primary" style={{ padding: '0.9rem 2.2rem', fontSize: '1rem' }}>
            Create Your Account Free
          </Link>
        </div>
      </section>
    </div>
  );
};

export default LandingPage;
