function parseRecordDate(value) {
  if (!value) return null;
  const normalized = String(value).includes('T')
    ? String(value)
    : String(value).replace(' ', 'T');
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? null : date;
}

function startOfDay(date) {
  return new Date(date.getFullYear(), date.getMonth(), date.getDate());
}

function inputDateStart(value) {
  if (!value) return null;
  const date = new Date(`${value}T00:00:00`);
  return Number.isNaN(date.getTime()) ? null : date;
}

function isWithinDateFilter(record, filters, now) {
  const { dateFilter, startDate, endDate } = filters;
  if (!dateFilter || dateFilter === 'all') return true;

  const createdAt = parseRecordDate(record.created_at);
  if (!createdAt) return false;

  const today = startOfDay(now);
  if (dateFilter === 'today') {
    const tomorrow = new Date(today);
    tomorrow.setDate(tomorrow.getDate() + 1);
    return createdAt >= today && createdAt < tomorrow;
  }

  if (dateFilter === 'last7' || dateFilter === 'last30') {
    const days = dateFilter === 'last7' ? 7 : 30;
    const start = new Date(today);
    start.setDate(start.getDate() - (days - 1));
    const tomorrow = new Date(today);
    tomorrow.setDate(tomorrow.getDate() + 1);
    return createdAt >= start && createdAt < tomorrow;
  }

  if (dateFilter === 'custom') {
    const start = inputDateStart(startDate);
    const end = inputDateStart(endDate);
    if (start && createdAt < start) return false;
    if (end) {
      const endExclusive = new Date(end);
      endExclusive.setDate(endExclusive.getDate() + 1);
      if (createdAt >= endExclusive) return false;
    }
  }

  return true;
}

export function filterHistoryRecords(records, filters = {}, now = new Date()) {
  const query = (filters.searchTerm || '').trim().toLowerCase();
  const emotion = (filters.emotionFilter || '').toLowerCase();
  const sentiment = (filters.sentimentFilter || '').toLowerCase();

  return records.filter((record) => {
    const recordEmotion = (record.primary_emotion || '').toLowerCase();
    const recordSentiment = (record.sentiment || '').toLowerCase();
    const searchableText = [
      record.original_text,
      recordEmotion,
      recordSentiment,
    ].filter(Boolean).join(' ').toLowerCase();

    return (
      (!query || searchableText.includes(query)) &&
      (!emotion || recordEmotion === emotion) &&
      (!sentiment || recordSentiment === sentiment) &&
      isWithinDateFilter(record, filters, now)
    );
  });
}
