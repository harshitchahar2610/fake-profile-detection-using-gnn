const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

async function fetchJson(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const response = await fetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options.headers
    }
  });
  if (!response.ok) {
    let errDetail = 'API Request Failed';
    try {
      const errJson = await response.json();
      errDetail = errJson.detail || errDetail;
    } catch (_) {}
    throw new Error(errDetail);
  }
  return response.json();
}

export const api = {
  getHealth: () => fetchJson('/health'),
  getModels: () => fetchJson('/api/models'),
  getMetrics: () => fetchJson('/api/metrics'),
  getAccounts: (limit = 50, offset = 0, label_filter = null) => {
    let q = `/api/accounts?limit=${limit}&offset=${offset}`;
    if (label_filter !== null) q += `&label_filter=${label_filter}`;
    return fetchJson(q);
  },
  getAccountDetail: (node_id) => fetchJson(`/api/accounts/${node_id}`),
  predictAccount: (node_id, model_name = 'graphsage') =>
    fetchJson(`/api/predict/${node_id}`, {
      method: 'POST',
      body: JSON.stringify({ model_name })
    }),
  explainAccount: (node_id, model_name = 'graphsage') =>
    fetchJson(`/api/explain/${node_id}`, {
      method: 'POST',
      body: JSON.stringify({ model_name })
    }),
  getGraph: (node_id, max_neighbors = 25) =>
    fetchJson(`/api/graph/${node_id}?max_neighbors=${max_neighbors}`)
};

