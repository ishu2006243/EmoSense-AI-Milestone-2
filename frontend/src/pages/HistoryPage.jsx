import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertCircle,
  ArrowRight,
  Calendar,
  Download,
  FileText,
  Filter,
  History,
  Loader2,
  PenTool,
  RefreshCw,
  Search,
  Trash2,
  X,
} from 'lucide-react';
import { api } from '../services/api';
import EmotionBadge from '../components/EmotionBadge';
import SentimentIndicator from '../components/SentimentIndicator';
import LoadingSpinner from '../components/LoadingSpinner';
import { filterHistoryRecords } from '../utils/history';

const HISTORY_PAGE_SIZE = 200;

function formatAnalysisDate(value) {
  if (!value) return 'Date unavailable';
  const date = new Date(String(value).replace(' ', 'T'));
  return Number.isNaN(date.getTime()) ? 'Date unavailable' : date.toLocaleString();
}

function getRecommendationTitle(recommendation) {
  if (typeof recommendation === 'string') return recommendation;
  return recommendation?.title || recommendation?.category || 'Personalized recommendation';
}

export const HistoryPage = () => {
  const [records, setRecords] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [actionError, setActionError] = useState('');
  const [downloadError, setDownloadError] = useState('');
  const [searchTerm, setSearchTerm] = useState('');
  const [sentimentFilter, setSentimentFilter] = useState('');
  const [emotionFilter, setEmotionFilter] = useState('');
  const [dateFilter, setDateFilter] = useState('all');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [deletingId, setDeletingId] = useState(null);
  const [downloading, setDownloading] = useState('');

  const fetchHistory = async () => {
    try {
      setLoading(true);
      setError('');
      const allRecords = [];
      let offset = 0;
      let page;

      do {
        page = await api.getHistory({
          limit: HISTORY_PAGE_SIZE,
          offset,
        });
        if (!Array.isArray(page)) {
          throw new Error('The history response was not in the expected format.');
        }
        allRecords.push(...page);
        offset += page.length;
      } while (page.length === HISTORY_PAGE_SIZE);

      setRecords(allRecords);
    } catch (err) {
      setError(err.message || 'Failed to fetch analysis history.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  const filteredRecords = useMemo(
    () => filterHistoryRecords(records, {
      searchTerm,
      emotionFilter,
      sentimentFilter,
      dateFilter,
      startDate,
      endDate,
    }),
    [
      records,
      searchTerm,
      emotionFilter,
      sentimentFilter,
      dateFilter,
      startDate,
      endDate,
    ]
  );

  const handleDelete = async (event, id) => {
    event.preventDefault();
    event.stopPropagation();

    if (!window.confirm('Delete this analysis record? This action cannot be undone.')) {
      return;
    }

    try {
      setDeletingId(id);
      await api.deleteRecord(id);
      setRecords((current) => current.filter((record) => record.id !== id));
    } catch (err) {
      setActionError(`Could not delete the record: ${err.message}`);
    } finally {
      setDeletingId(null);
    }
  };

  const handleExport = async (format) => {
    setDownloading(format);
    setDownloadError('');
    try {
      if (format === 'csv') {
        await api.downloadCsv();
      } else {
        await api.downloadPdf();
      }
    } catch (err) {
      setDownloadError(err.message || `Could not download the ${format.toUpperCase()} report.`);
    } finally {
      setDownloading('');
    }
  };

  const hasActiveFilters = Boolean(
    searchTerm || sentimentFilter || emotionFilter ||
    dateFilter !== 'all' || startDate || endDate
  );

  const resetFilters = () => {
    setSearchTerm('');
    setSentimentFilter('');
    setEmotionFilter('');
    setDateFilter('all');
    setStartDate('');
    setEndDate('');
  };

  return (
    <section className="history-page">
      <header className="history-page-header">
        <div>
          <div className="history-eyebrow">
            <History size={16} />
            Your reflection journey
          </div>
          <h1>Reflection History</h1>
          <p>
            Revisit your emotional insights, notice patterns, and return to
            recommendations that supported you.
          </p>
        </div>
        <div className="history-header-actions">
          <button
            type="button"
            className="btn-secondary history-export-button"
            onClick={() => handleExport('csv')}
            disabled={Boolean(downloading)}
          >
            {downloading === 'csv'
              ? <Loader2 size={17} className="animate-spin" />
              : <Download size={17} />}
            {downloading === 'csv' ? 'Preparing CSV…' : 'Export CSV'}
          </button>
          <button
            type="button"
            className="btn-secondary history-export-button"
            onClick={() => handleExport('pdf')}
            disabled={Boolean(downloading)}
          >
            {downloading === 'pdf'
              ? <Loader2 size={17} className="animate-spin" />
              : <FileText size={17} />}
            {downloading === 'pdf' ? 'Preparing PDF…' : 'Export PDF'}
          </button>
          <Link to="/analyze" className="btn-primary history-new-analysis">
            <PenTool size={17} />
            New Analysis
          </Link>
        </div>
      </header>

      <div className="history-toolbar glass-card">
        <div className="history-search">
          <label className="sr-only" htmlFor="history-search">Search history</label>
          <Search size={18} aria-hidden="true" />
          <input
            id="history-search"
            type="search"
            placeholder="Search text, emotion, or sentiment…"
            value={searchTerm}
            onChange={(event) => setSearchTerm(event.target.value)}
          />
          {searchTerm && (
            <button
              type="button"
              className="history-clear-search"
              onClick={() => setSearchTerm('')}
              aria-label="Clear search"
              title="Clear search"
            >
              <X size={17} />
            </button>
          )}
        </div>

        <div className="history-filters">
          <label className="history-filter">
            <span><Filter size={15} /> Emotion</span>
            <select
              className="form-select"
              value={emotionFilter}
              onChange={(event) => setEmotionFilter(event.target.value)}
            >
              <option value="">All emotions</option>
              <option value="happiness">Happiness</option>
              <option value="sadness">Sadness</option>
              <option value="anger">Anger</option>
              <option value="fear">Fear</option>
              <option value="surprise">Surprise</option>
              <option value="neutral">Neutral</option>
            </select>
          </label>

          <label className="history-filter">
            <span><Filter size={15} /> Sentiment</span>
            <select
              className="form-select"
              value={sentimentFilter}
              onChange={(event) => setSentimentFilter(event.target.value)}
            >
              <option value="">All sentiments</option>
              <option value="positive">Positive</option>
              <option value="negative">Negative</option>
              <option value="neutral">Neutral</option>
            </select>
          </label>

          <label className="history-filter">
            <span><Calendar size={15} /> Date</span>
            <select
              className="form-select"
              value={dateFilter}
              onChange={(event) => setDateFilter(event.target.value)}
            >
              <option value="all">Any time</option>
              <option value="today">Today</option>
              <option value="last7">Last 7 days</option>
              <option value="last30">Last 30 days</option>
              <option value="custom">Custom range</option>
            </select>
          </label>
        </div>

        {dateFilter === 'custom' && (
          <div className="history-custom-range">
            <label>
              <span>From</span>
              <input
                className="form-input"
                type="date"
                value={startDate}
                onChange={(event) => setStartDate(event.target.value)}
              />
            </label>
            <label>
              <span>To</span>
              <input
                className="form-input"
                type="date"
                value={endDate}
                onChange={(event) => setEndDate(event.target.value)}
              />
            </label>
          </div>
        )}

        <div className="history-toolbar-footer">
          <span aria-live="polite">
            {loading
              ? 'Loading reflections…'
              : `${filteredRecords.length} of ${records.length} reflections`}
          </span>
          {hasActiveFilters && (
            <button type="button" className="history-reset-button" onClick={resetFilters}>
              <RefreshCw size={14} />
              Reset filters
            </button>
          )}
        </div>
      </div>

      {downloadError && (
        <div className="alert-error" role="alert">
          <AlertCircle size={18} />
          <span>{downloadError}</span>
        </div>
      )}

      {actionError && (
        <div className="alert-error" role="alert">
          <AlertCircle size={18} />
          <span>{actionError}</span>
        </div>
      )}

      {error && (
        <div className="alert-error history-alert" role="alert">
          <AlertCircle size={18} />
          <span>{error}</span>
          <button type="button" className="btn-outline" onClick={fetchHistory}>
            <RefreshCw size={15} /> Retry
          </button>
        </div>
      )}

      {loading ? (
        <LoadingSpinner text="Fetching your recorded reflections..." />
      ) : error && records.length === 0 ? null : filteredRecords.length === 0 ? (
        <div className="empty-state history-empty">
          <div className="empty-icon">
            <History size={28} />
          </div>
          <h3>{records.length === 0 ? 'No Reflections Saved Yet' : 'No Matching Reflections Found'}</h3>
          <p>
            {records.length === 0
              ? 'Begin tracking your emotional well-being by creating your first text analysis.'
              : 'Try a different search or reset your filters to see more reflections.'}
          </p>
          {records.length === 0 ? (
            <Link to="/analyze" className="btn-primary">
              Analyze a Reflection <ArrowRight size={16} />
            </Link>
          ) : (
            <button type="button" className="btn-outline" onClick={resetFilters}>
              Reset filters
            </button>
          )}
        </div>
      ) : (
        <div className="history-list">
          {filteredRecords.map((item) => {
            const transformer = item.analysis_metadata?.transformer;
            const detectedEmotions = transformer?.available && Array.isArray(transformer.predictions)
              ? transformer.predictions
              : [];
            const modelUsed = transformer?.available
              ? transformer.model?.name || transformer.model?.architecture || 'Transformer'
              : 'Lexical baseline';
            const score = item.emotion_scores?.[item.primary_emotion];
            const confidence = typeof score === 'number' && Number.isFinite(score)
              ? score
              : undefined;
            const recommendations = Array.isArray(item.recommendations)
              ? item.recommendations
              : [];

            return (
              <article className="history-card glass-card" key={item.id}>
                <div className="history-card-header">
                  <div className="history-record-date">
                    <Calendar size={15} />
                    <time>{formatAnalysisDate(item.created_at)}</time>
                    <span className="history-record-id">ID #{item.id}</span>
                  </div>
                  <div className="history-card-badges">
                    <EmotionBadge emotion={item.primary_emotion} score={confidence} size="sm" />
                    <SentimentIndicator
                      sentiment={item.sentiment}
                      compound={typeof item.compound_score === 'number' ? item.compound_score : undefined}
                      size="sm"
                    />
                    <button
                      type="button"
                      onClick={(event) => handleDelete(event, item.id)}
                      className="history-delete-button"
                      title="Delete record"
                      aria-label={`Delete analysis ${item.id}`}
                      disabled={deletingId === item.id}
                    >
                      {deletingId === item.id
                        ? <Loader2 size={16} className="animate-spin" />
                        : <Trash2 size={16} />}
                    </button>
                  </div>
                </div>

                <div className="history-card-content">
                  <div className="history-reflection">
                    <h2>Original reflection</h2>
                    <p>{item.original_text || 'No original text was stored.'}</p>
                    <div className="history-model-note">
                      <span>
                        Emotion confidence:{' '}
                        <strong>
                          {confidence === undefined ? 'Unavailable' : `${(confidence * 100).toFixed(0)}%`}
                        </strong>
                      </span>
                      <span>Model: {modelUsed}</span>
                      {detectedEmotions.length > 0 && (
                        <span>
                          AI detections: {detectedEmotions.map(({ emotion, confidence: detectionScore }) => (
                            `${emotion || 'Emotion'} ${Number.isFinite(detectionScore)
                              ? `${(detectionScore * 100).toFixed(0)}%`
                              : 'score unavailable'}`
                          )).join(', ')}
                        </span>
                      )}
                      {transformer?.available && detectedEmotions.length === 0 && (
                        <span>No transformer emotion passed the threshold</span>
                      )}
                    </div>
                  </div>

                  <aside className="history-recommendations">
                    <h2>Recommendations</h2>
                    {recommendations.length > 0 ? (
                      <>
                        <ul>
                          {recommendations.slice(0, 2).map((recommendation, index) => (
                            <li key={recommendation?.id || recommendation?.recommendation_id || index}>
                              <strong>{getRecommendationTitle(recommendation)}</strong>
                              {recommendation?.description && (
                                <span>{recommendation.description}</span>
                              )}
                            </li>
                          ))}
                        </ul>
                        {recommendations.length > 2 && (
                          <span className="history-more-recommendations">
                            +{recommendations.length - 2} more in details
                          </span>
                        )}
                      </>
                    ) : (
                      <p className="history-no-recommendations">No recommendations recorded.</p>
                    )}
                  </aside>
                </div>

                <div className="history-card-footer">
                  <Link to={`/results/${item.id}`} className="history-details-link">
                    View details and recommendations <ArrowRight size={15} />
                  </Link>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
};

export default HistoryPage;
