import React, { useState, useEffect } from 'react';
import { Link } from 'react-router-dom';
import { 
  History, Search, Filter, Trash2, Calendar, 
  ArrowRight, PenTool, AlertCircle, RefreshCw 
} from 'lucide-react';
import { api } from '../services/api';
import EmotionBadge from '../components/EmotionBadge';
import SentimentIndicator from '../components/SentimentIndicator';
import LoadingSpinner from '../components/LoadingSpinner';

export const HistoryPage = () => {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [sentimentFilter, setSentimentFilter] = useState('');
  const [emotionFilter, setEmotionFilter] = useState('');
  const [deletingId, setDeletingId] = useState(null);

  const fetchHistory = async () => {
    try {
      setLoading(true);
      setError('');
      const params = {};
      if (sentimentFilter) params.sentiment = sentimentFilter;
      if (emotionFilter) params.emotion = emotionFilter;
      const data = await api.getHistory(params);
      setRecords(data);
    } catch (err) {
      setError(err.message || 'Failed to fetch analysis history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, [sentimentFilter, emotionFilter]);

  const handleDelete = async (e, id) => {
    e.preventDefault();
    e.stopPropagation();

    if (!window.confirm('Are you sure you want to delete this analysis record? This action cannot be undone.')) {
      return;
    }

    try {
      setDeletingId(id);
      await api.deleteRecord(id);
      setRecords((prev) => prev.filter((r) => r.id !== id));
    } catch (err) {
      alert(`Could not delete record: ${err.message}`);
    } finally {
      setDeletingId(null);
    }
  };

  const filteredRecords = records.filter((r) => {
    if (!searchTerm.trim()) return true;
    const query = searchTerm.toLowerCase();
    return (
      r.original_text.toLowerCase().includes(query) ||
      r.primary_emotion.toLowerCase().includes(query) ||
      r.sentiment.toLowerCase().includes(query)
    );
  });

  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem', marginBottom: '2rem' }}>
        <div>
          <h1 style={{ fontSize: '2.2rem', marginBottom: '0.25rem' }}>Reflection History</h1>
          <p style={{ color: 'var(--text-secondary)' }}>
            Review past emotional analyses, identify growth trends, and revisit self-care guidance.
          </p>
        </div>

        <Link to="/analyze" className="btn-primary" style={{ padding: '0.75rem 1.6rem' }}>
          <PenTool size={16} /> New Analysis
        </Link>
      </div>

      {/* Filter and Search Bar */}
      <div className="glass-card" style={{ padding: '1.25rem 1.5rem', marginBottom: '2rem' }}>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '1rem', alignItems: 'center', justifyContent: 'space-between' }}>
          {/* Search Box */}
          <div style={{ position: 'relative', flex: '1 1 260px' }}>
            <Search size={16} style={{ position: 'absolute', left: '12px', top: '50%', transform: 'translateY(-50%)', color: 'var(--text-muted)' }} />
            <input
              type="text"
              placeholder="Search reflections by keywords..."
              className="form-input"
              style={{ paddingLeft: '36px', height: '42px', fontSize: '0.9rem' }}
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
          </div>

          {/* Filters */}
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', alignItems: 'center' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <Filter size={15} style={{ color: 'var(--text-muted)' }} />
              <select
                className="form-select"
                style={{ height: '42px', padding: '0 1rem', fontSize: '0.88rem' }}
                value={sentimentFilter}
                onChange={(e) => setSentimentFilter(e.target.value)}
              >
                <option value="">All Sentiments</option>
                <option value="positive">Positive</option>
                <option value="negative">Negative</option>
                <option value="neutral">Neutral</option>
              </select>
            </div>

            <select
              className="form-select"
              style={{ height: '42px', padding: '0 1rem', fontSize: '0.88rem' }}
              value={emotionFilter}
              onChange={(e) => setEmotionFilter(e.target.value)}
            >
              <option value="">All Emotions</option>
              <option value="happiness">Happiness</option>
              <option value="sadness">Sadness</option>
              <option value="anger">Anger</option>
              <option value="fear">Fear / Anxiety</option>
              <option value="surprise">Surprise</option>
              <option value="neutral">Neutral</option>
            </select>

            {(sentimentFilter || emotionFilter || searchTerm) && (
              <button
                onClick={() => {
                  setSentimentFilter('');
                  setEmotionFilter('');
                  setSearchTerm('');
                }}
                className="btn-outline"
                style={{ height: '42px', padding: '0 0.9rem', fontSize: '0.82rem' }}
              >
                Reset
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Loading & Error States */}
      {loading ? (
        <LoadingSpinner text="Fetching your recorded reflections..." />
      ) : error ? (
        <div className="alert-error">
          <AlertCircle size={18} />
          <span>{error}</span>
        </div>
      ) : filteredRecords.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon">
            <History size={28} />
          </div>
          <h3>{records.length === 0 ? 'No Reflections Saved Yet' : 'No Matching Reflections Found'}</h3>
          <p>
            {records.length === 0
              ? 'Begin tracking your emotional well-being by creating your very first text analysis.'
              : 'Try clearing your search terms or filter selections to view your recorded history.'}
          </p>
          <Link to="/analyze" className="btn-primary">
            Analyze New Reflection <ArrowRight size={16} />
          </Link>
        </div>
      ) : (
        /* History Card List */
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          {filteredRecords.map((item) => {
            const transformer = item.analysis_metadata?.transformer;
            const detectedEmotions = transformer?.available && Array.isArray(transformer.predictions)
              ? transformer.predictions
              : [];
            const modelUsed = transformer?.available
              ? transformer.model?.name || transformer.model?.architecture || 'Transformer'
              : 'Lexical baseline';

            return (
              <div
                key={item.id}
                className="glass-card"
                style={{
                  padding: '1.25rem 1.5rem',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.85rem',
                  position: 'relative',
                }}
              >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                  <Calendar size={14} />
                  <span>{item.created_at ? new Date(item.created_at).toLocaleString() : 'Recent'}</span>
                  <span>•</span>
                  <span>ID #{item.id}</span>
                </div>

                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                  <EmotionBadge emotion={item.primary_emotion} size="sm" />
                  <SentimentIndicator sentiment={item.sentiment} compound={item.compound_score} size="sm" />
                  <button
                    onClick={(e) => handleDelete(e, item.id)}
                    className="btn-outline"
                    style={{ padding: '0.35rem 0.65rem', border: 'none', color: '#EF4444' }}
                    title="Delete record"
                    disabled={deletingId === item.id}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>

              <p style={{ fontSize: '1rem', color: 'var(--text-main)', fontStyle: 'italic', lineHeight: '1.5' }}>
                "{item.original_text.length > 250 ? item.original_text.slice(0, 250) + '...' : item.original_text}"
              </p>

              <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                <strong>Model used:</strong> {modelUsed}
                {detectedEmotions.length > 0 ? (
                  <span>
                    {' · Detected emotions: '}
                    {detectedEmotions.map(({ emotion, confidence }) => `${emotion} ${(confidence * 100).toFixed(0)}%`).join(', ')}
                  </span>
                ) : transformer?.available ? (
                  <span> · No transformer emotion met the threshold</span>
                ) : null}
              </div>

              <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '0.25rem' }}>
                <Link
                  to={`/results/${item.id}`}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '0.35rem',
                    color: 'var(--primary)',
                    fontWeight: 600,
                    fontSize: '0.88rem',
                  }}
                >
                  View Full Synthesis & Recommendations <ArrowRight size={15} />
                </Link>
              </div>
            </div>
            );
          })}
        </div>
      )}
    </div>
  );
};

export default HistoryPage;
