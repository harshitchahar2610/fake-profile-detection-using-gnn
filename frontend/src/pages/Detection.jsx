import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { UserCheck, ShieldAlert, Cpu, Share2, HelpCircle, ArrowRight } from 'lucide-react';

export default function Detection({ onSelectAccount, onNavigate }) {
  const [nodeId, setNodeId] = useState(42);
  const [modelName, setModelName] = useState('graphsage');
  const [models, setModels] = useState([]);
  const [accounts, setAccounts] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function init() {
      try {
        const [mList, accList] = await Promise.all([
          api.getModels(),
          api.getAccounts(25, 0)
        ]);
        setModels(mList);
        setAccounts(accList);
      } catch (err) {
        console.error("Init error", err);
      }
    }
    init();
  }, []);

  const handlePredict = async (targetId = nodeId) => {
    setLoading(true);
    setError(null);
    try {
      const [predData, detailData] = await Promise.all([
        api.predictAccount(targetId, modelName),
        api.getAccountDetail(targetId)
      ]);
      setPrediction(predData);
      setProfile(detailData);
      if (onSelectAccount) {
        onSelectAccount(targetId);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    handlePredict(42);
  }, [modelName]);

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Account Bot Detection Inference</h1>
        <p className="page-subtitle">
          Evaluate individual accounts against trained Graph Neural Networks and classical ML models using genuine graph context.
        </p>
      </div>

      <div className="grid-3" style={{ marginBottom: '2rem' }}>
        {/* Controls Card */}
        <div className="card" style={{ gridColumn: 'span 1' }}>
          <div className="card-title">Detection Parameters</div>
          
          <div style={{ marginBottom: '1.25rem' }}>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#94a3b8', marginBottom: '0.4rem' }}>
              Select Sample Account
            </label>
            <select
              className="select-input"
              value={nodeId}
              onChange={(e) => {
                const val = Number(e.target.value);
                setNodeId(val);
                handlePredict(val);
              }}
            >
              {accounts.map((acc) => (
                <option key={acc.node_id} value={acc.node_id}>
                  Account #{acc.node_id} ({acc.ground_truth_class})
                </option>
              ))}
            </select>
          </div>

          <div style={{ marginBottom: '1.25rem' }}>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#94a3b8', marginBottom: '0.4rem' }}>
              Or Enter Custom Node ID (0 - 10,198)
            </label>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              <input
                type="number"
                min="0"
                max="10198"
                className="text-input"
                value={nodeId}
                onChange={(e) => setNodeId(Number(e.target.value))}
              />
              <button className="btn-primary" onClick={() => handlePredict(nodeId)} disabled={loading}>
                Run
              </button>
            </div>
          </div>

          <div style={{ marginBottom: '1.25rem' }}>
            <label style={{ display: 'block', fontSize: '0.85rem', color: '#94a3b8', marginBottom: '0.4rem' }}>
              Classification Model
            </label>
            <select
              className="select-input"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <optgroup label="Graph Neural Networks (Graph + Features)">
                <option value="graphsage">GraphSAGE (Highest Accuracy)</option>
                <option value="rgcn">RGCN (Multi-Relational)</option>
                <option value="gcn">GCN (Graph Convolutional)</option>
              </optgroup>
              <optgroup label="Classical Baselines (Profile Features Only)">
                <option value="random_forest">Random Forest</option>
                <option value="gradient_boosting">Gradient Boosting</option>
                <option value="logistic_regression">Logistic Regression</option>
              </optgroup>
            </select>
          </div>

          {prediction && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '1.5rem' }}>
              <button
                className="btn-primary"
                style={{ background: '#1e293b', border: '1px solid #334155' }}
                onClick={() => onNavigate('explorer')}
              >
                <Share2 size={16} />
                Explore Neighborhood Subgraph
              </button>
              <button
                className="btn-primary"
                style={{ background: '#1e293b', border: '1px solid #334155' }}
                onClick={() => onNavigate('explain')}
              >
                <HelpCircle size={16} />
                Inspect Model Attributions
              </button>
            </div>
          )}
        </div>

        {/* Prediction Results Card */}
        <div className="card" style={{ gridColumn: 'span 2' }}>
          <div className="card-title">
            <span>Model Prediction Result</span>
            {prediction && (
              <span className={`badge ${prediction.model_type === 'Graph-GNN' ? 'badge-model-gnn' : 'badge-model-baseline'}`}>
                {prediction.model_type}
              </span>
            )}
          </div>

          {error && (
            <div style={{ color: '#f43f5e', padding: '1rem', background: 'rgba(244, 63, 94, 0.1)', borderRadius: 8 }}>
              {error}
            </div>
          )}

          {loading && (
            <div style={{ padding: '3rem', textAlign: 'center', color: '#94a3b8' }}>
              Running neural inference on account #{nodeId}...
            </div>
          )}

          {!loading && prediction && (
            <div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '1.25rem', background: '#0b1120', borderRadius: 8, marginBottom: '1.5rem', border: '1px solid #27354f' }}>
                <div>
                  <div style={{ fontSize: '0.85rem', color: '#94a3b8' }}>PREDICTED ACCOUNT STATUS</div>
                  <div style={{ fontSize: '1.8rem', fontWeight: 800, color: prediction.predicted_class === 'Bot' ? '#f43f5e' : '#38bdf8', display: 'flex', alignItems: 'center', gap: 10 }}>
                    {prediction.predicted_class === 'Bot' ? <ShieldAlert size={28} /> : <UserCheck size={28} />}
                    {prediction.predicted_class.toUpperCase()}
                  </div>
                </div>

                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: '0.85rem', color: '#94a3b8' }}>MODEL CONFIDENCE</div>
                  <div style={{ fontSize: '1.8rem', fontWeight: 800, color: '#f8fafc' }}>
                    {(prediction.confidence * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* Class Probability Distribution */}
              <div style={{ marginBottom: '1.5rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.85rem', marginBottom: '0.4rem' }}>
                  <span style={{ color: '#38bdf8' }}>Human Probability: {(prediction.probabilities.Human * 100).toFixed(1)}%</span>
                  <span style={{ color: '#f43f5e' }}>Bot Probability: {(prediction.probabilities.Bot * 100).toFixed(1)}%</span>
                </div>
                <div style={{ height: 10, background: '#1e293b', borderRadius: 5, overflow: 'hidden', display: 'flex' }}>
                  <div style={{ width: `${prediction.probabilities.Human * 100}%`, background: '#38bdf8', transition: 'width 0.4s ease' }} />
                  <div style={{ width: `${prediction.probabilities.Bot * 100}%`, background: '#f43f5e', transition: 'width 0.4s ease' }} />
                </div>
              </div>

              {/* Profile Feature Table */}
              {profile && (
                <div>
                  <h4 style={{ fontSize: '0.9rem', fontWeight: 700, marginBottom: '0.75rem', color: '#94a3b8' }}>
                    Profile Attributes & Graph Degrees
                  </h4>
                  <div className="table-container">
                    <table className="styled-table">
                      <tbody>
                        <tr>
                          <td><strong>Account ID</strong></td>
                          <td>#{profile.node_id}</td>
                          <td><strong>Graph Degree</strong></td>
                          <td>{profile.degree} connections</td>
                        </tr>
                        <tr>
                          <td><strong>Followers (Normalized)</strong></td>
                          <td>{profile.profile_features.followers_count_normalized}</td>
                          <td><strong>Friends (Normalized)</strong></td>
                          <td>{profile.profile_features.friends_count_normalized}</td>
                        </tr>
                        <tr>
                          <td><strong>Verified Badge</strong></td>
                          <td>{profile.profile_features.verified > 0.5 ? 'Yes' : 'No'}</td>
                          <td><strong>Default Profile Pic</strong></td>
                          <td>{profile.profile_features.default_profile_image > 0.5 ? 'Yes' : 'No'}</td>
                        </tr>
                        <tr>
                          <td><strong>Text Embedding Dim</strong></td>
                          <td>{profile.profile_features.text_embedding_dim} dims (RoBERTa)</td>
                          <td><strong>Embedding Norm</strong></td>
                          <td>{profile.profile_features.text_embedding_l2_norm}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div className="alert-box">
                <strong>Probability Disclaimer:</strong> {prediction.disclaimer}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

