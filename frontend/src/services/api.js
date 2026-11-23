const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

/**
 * Universal API client for EmoSense AI
 */
async function request(endpoint, options = {}) {
  const token = localStorage.getItem('emosense_token');
  const headers = {
    'Content-Type': 'application/json',
    ...(token ? { 'Authorization': `Bearer ${token}` } : {}),
    ...options.headers,
  };

  const url = `${API_BASE_URL}${endpoint}`;
  try {
    const response = await fetch(url, {
      ...options,
      headers,
    });

    if (response.status === 401) {
      // Clear token if expired or unauthorized
      if (token) {
        localStorage.removeItem('emosense_token');
        localStorage.removeItem('emosense_user');
        window.dispatchEvent(new Event('auth:unauthorized'));
      }
    }

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      const errorMsg = data.detail || (Array.isArray(data) ? data[0]?.msg : 'An unexpected error occurred.');
      throw new Error(errorMsg);
    }

    return data;
  } catch (error) {
    if (error.name === 'TypeError' && error.message.includes('fetch')) {
      throw new Error('Unable to connect to EmoSense backend. Please ensure the backend server is running.');
    }
    throw error;
  }
}

export const api = {
  // Auth
  register: (payload) => request('/register', { method: 'POST', body: JSON.stringify(payload) }),
  login: (payload) => request('/login', { method: 'POST', body: JSON.stringify(payload) }),
  getMe: () => request('/me', { method: 'GET' }),

  // Analysis
  analyze: (payload) => {
    if (!payload || payload.consent !== true) {
      return Promise.reject(new Error('Please provide your consent before analyzing your text.'));
    }
    return request('/analyze', { method: 'POST', body: JSON.stringify(payload) });
  },
  getHistory: (params = {}) => {
    const query = new URLSearchParams();
    if (params.sentiment) query.append('sentiment', params.sentiment);
    if (params.emotion) query.append('emotion', params.emotion);
    if (params.limit) query.append('limit', params.limit);
    if (params.offset) query.append('offset', params.offset);
    const queryString = query.toString();
    return request(`/analysis-history${queryString ? `?${queryString}` : ''}`, { method: 'GET' });
  },
  getRecord: (id) => request(`/analysis-history/${id}`, { method: 'GET' }),
  deleteRecord: (id) => request(`/analysis-history/${id}`, { method: 'DELETE' }),

  // Dashboard
  getDashboardStats: () => request('/dashboard/stats', { method: 'GET' }),
  // Dashboard

// Recommendation Feedback


  // Health
  checkHealth: () => request('/health', { method: 'GET' }),
};

export default api;
