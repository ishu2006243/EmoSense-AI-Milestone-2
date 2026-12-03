import { describe, expect, it } from 'vitest';
import { filterHistoryRecords } from '../src/utils/history.js';

const records = [
  {
    id: 1,
    original_text: 'Feeling joyful after a good conversation.',
    primary_emotion: 'happiness',
    sentiment: 'positive',
    created_at: '2026-06-15 09:30:00',
  },
  {
    id: 2,
    original_text: 'I feel worried about tomorrow.',
    primary_emotion: 'fear',
    sentiment: 'negative',
    created_at: '2026-06-09 16:00:00',
  },
  {
    id: 3,
    original_text: 'A quiet day.',
    primary_emotion: 'neutral',
    sentiment: 'neutral',
    created_at: '2026-05-20 12:00:00',
  },
  {
    id: 4,
    original_text: 'An older reflection.',
    primary_emotion: 'sadness',
    sentiment: 'negative',
    created_at: '2026-05-10 12:00:00',
  },
  {
    id: 5,
    original_text: 'Record without a timestamp.',
    primary_emotion: 'neutral',
    sentiment: 'neutral',
    created_at: null,
  },
];

const now = new Date('2026-06-15T12:00:00');

describe('analysis history filters', () => {
  it('searches original text, primary emotion, and sentiment case-insensitively', () => {
    expect(filterHistoryRecords(records, { searchTerm: 'JOYFUL' }, now).map((r) => r.id))
      .toEqual([1]);
    expect(filterHistoryRecords(records, { searchTerm: 'FEAR' }, now).map((r) => r.id))
      .toEqual([2]);
    expect(filterHistoryRecords(records, { searchTerm: 'POSITIVE' }, now).map((r) => r.id))
      .toEqual([1]);
  });

  it('combines search, emotion, and sentiment filters', () => {
    const result = filterHistoryRecords(records, {
      searchTerm: 'conversation',
      emotionFilter: 'happiness',
      sentimentFilter: 'positive',
    }, now);

    expect(result.map((record) => record.id)).toEqual([1]);
  });

  it('applies today, last-seven-days, and last-thirty-days date filters', () => {
    expect(filterHistoryRecords(records, { dateFilter: 'today' }, now).map((r) => r.id))
      .toEqual([1]);
    expect(filterHistoryRecords(records, { dateFilter: 'last7' }, now).map((r) => r.id))
      .toEqual([1, 2]);
    expect(filterHistoryRecords(records, { dateFilter: 'last30' }, now).map((r) => r.id))
      .toEqual([1, 2, 3]);
  });

  it('includes both ends of a custom date range and excludes records without dates', () => {
    const result = filterHistoryRecords(records, {
      dateFilter: 'custom',
      startDate: '2026-05-20',
      endDate: '2026-06-09',
    }, now);

    expect(result.map((record) => record.id)).toEqual([2, 3]);
  });
});
