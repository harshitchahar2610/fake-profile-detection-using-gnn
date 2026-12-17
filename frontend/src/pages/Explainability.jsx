import React, { useState, useEffect } from 'react';
import { api } from '../services/api';

export default function Explainability({ selectedNodeId, onSelectNode, theme = 'dark' }) {
  const [nodeId, setNodeId] = useState(selectedNodeId || 42);
  const [modelName, setModelName] = useState('graphsage');
  const [explanation, setExplanation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const tealColor = theme === 'light' ? '#0f9d84' : '#63e1c8';
  const coralColor = theme === 'light' ? '#d64541' : '#f17b77';

  useEffect(() => {
    if (selectedNodeId !== undefined && selectedNodeId !== nodeId) {
      setNodeId(selectedNodeId);
    }
  }, [selectedNodeId]);

  const loadExplanation = async (targetId = nodeId, mName = modelName) => {
    setLoading(true);
    setError(null);
    try {
      const data = await api.explainAccount(targetId, mName);
      setExplanation(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadExplanation(nodeId, modelName);
  }, [nodeId, modelName]);

  return (
    <div>
      <div className="page-header">
        <p className="section-kicker">05 / ATTRIBUTION</p>
        <h1 className="page-title">Model Explainability & Feature Attribution</h1>
        <p className="page-subtitle">
          Transparent sensitivity analysis and neighborhood influence metrics for individual account classifications.
        </p>
      </div>

      {/* Control bar */}
      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', gap: '1.25rem', flexWrap: 'wrap', alignItems: 'center' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>Target Node:</span>
            <input
              type="number"
              className="text-input"
              style={{ width: 110, fontFamily: 'Consolas, monospace' }}
              value={nodeId}
              onChange={(e) => setNodeId(Number(e.target.value))}
            />
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>Model:</span>
            <select
              className="select-input"
              style={{ width: 240 }}
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <option value="graphsage">GraphSAGE (Graph + Features)</option>
              <option value="rgcn">RGCN (Multi-Relational GNN)</option>
              <option value="gcn">GCN (Graph Convolutional)</option>
              <option value="random_forest">Random Forest (Tree Importances)</option>
              <option value="logistic_regression">Logistic Regression (Coefficients)</option>
            </select>
          </div>

          <button className="btn-primary" onClick={() => loadExplanation(nodeId, modelName)} disabled={loading}>
            Compute Explanations
          </button>
        </div>
      </div>

      {loading && (
        <div className="card" style={{ padding: '3rem', textAlign: 'center', color: tealColor, fontFamily: 'Consolas, monospace' }}>
          Computing gradients and evaluating neighborhood perturbations...
        </div>
      )}

      {error && (
        <div style={{ color: coralColor, padding: '1rem', background: 'rgba(241, 123, 119, 0.1)', border: '1px solid rgba(241, 123, 119, 0.35)', borderRadius: 8, marginBottom: '1.5rem' }}>
          {error}
        </div>
      )}

      {!loading && explanation && (
        <div className="grid-2" style={{ marginBottom: '2rem' }}>
          {/* Top Contributing Features */}
          <div className="card">
            <div className="card-title">
              <div>
                <p className="section-kicker">FEATURE SENSITIVITY</p>
                <span style={{ display: 'block', marginTop: 4 }}>Top Influential Profile Features</span>
              </div>
              <span className="badge badge-model-gnn">{explanation.method}</span>
            </div>

            <div className="table-container">
              <table className="styled-table">
                <thead>
                  <tr>
                    <th>Feature Name</th>
                    <th>Value</th>
                    <th>Sensitivity</th>
                    <th>Alignment</th>
                  </tr>
                </thead>
                <tbody>
                  {explanation.top_features.map((f, i) => (
                    <tr key={i}>
                      <td><code>{f.feature}</code></td>
                      <td>{f.value}</td>
                      <td>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <div style={{ width: 60, height: 6, background: 'rgba(155, 204, 195, 0.14)', borderRadius: 3, overflow: 'hidden' }}>
                            <div style={{ width: `${Math.min(100, (f.importance || f.attribution || 0) * 200)}%`, background: tealColor, height: '100%' }} />
                          </div>
                          <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>{f.importance || f.attribution}</span>
                        </div>
                      </td>
                      <td>
                        <span style={{ fontSize: '0.75rem', fontWeight: 700, color: (f.direction || '').includes('Bot') ? coralColor : tealColor }}>
                          {f.direction}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Influential Neighbors */}
          <div className="card">
            <div className="card-title">
              <div>
                <p className="section-kicker">NEIGHBOR PERTURBATION</p>
                <span style={{ display: 'block', marginTop: 4 }}>Influential Neighboring Nodes</span>
              </div>
              <span className="badge badge-model-gnn">Neighborhood Impact</span>
            </div>

            {explanation.influential_neighbors && explanation.influential_neighbors.length > 0 ? (
              <div className="table-container">
                <table className="styled-table">
                  <thead>
                    <tr>
                      <th>Neighbor ID</th>
                      <th>Relation</th>
                      <th>Impact Score (ΔP)</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {explanation.influential_neighbors.map((nb, i) => (
                      <tr key={i}>
                        <td><strong>#{nb.neighbor_id}</strong></td>
                        <td>
                          <span className="badge badge-model-gnn">
                            {nb.relation}
                          </span>
                        </td>
                        <td>{nb.impact_score}</td>
                        <td>
                          <button
                            className="btn-secondary"
                            style={{ padding: '0.25rem 0.6rem', fontSize: '0.72rem' }}
                            onClick={() => {
                              setNodeId(nb.neighbor_id);
                              if (onSelectNode) onSelectNode(nb.neighbor_id);
                            }}
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div style={{ padding: '2rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                {explanation.model_used.includes('forest') || explanation.model_used.includes('logistic')
                  ? 'Feature-only baseline models do not utilize neighborhood connectivity.'
                  : 'No significant single-neighbor perturbations detected for this account.'}
              </div>
            )}

            <div className="alert-box" style={{ marginTop: '1.5rem' }}>
              <strong>Epistemic Caution:</strong> {explanation.disclaimer}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
