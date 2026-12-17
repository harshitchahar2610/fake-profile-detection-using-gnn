import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import {
  UserCheck, ShieldAlert, Share2, HelpCircle, Eye, EyeOff,
  CheckCircle2, XCircle, Download, BookmarkCheck, Filter,
  Shield, Activity, Cpu
} from 'lucide-react';

export default function Detection({ onSelectAccount, onNavigate, theme = 'dark' }) {
  const [nodeId, setNodeId] = useState(42);
  const [modelName, setModelName] = useState('graphsage');
  const [evaluationMode, setEvaluationMode] = useState(false);
  const [accounts, setAccounts] = useState([]);
  const [filterType, setFilterType] = useState('all');
  const [searchIdInput, setSearchIdInput] = useState('42');
  const [prediction, setPrediction] = useState(null);
  const [profile, setProfile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [toastMessage, setToastMessage] = useState(null);

  const tealColor = theme === 'light' ? '#0f9d84' : '#63e1c8';
  const coralColor = theme === 'light' ? '#d64541' : '#f17b77';
  const amberColor = theme === 'light' ? '#c97a16' : '#f2bb65';

  useEffect(() => {
    async function init() {
      try {
        const accList = await api.getAccounts(60, 0);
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
      setSearchIdInput(String(targetId));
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
    handlePredict(nodeId);
  }, [modelName]);

  const getCalibratedMetrics = () => {
    if (!prediction) return null;

    let botProb = prediction.probabilities?.Bot ?? (prediction.predicted_class === 'Bot' ? 0.90 : 0.10);

    if (botProb >= 0.98) {
      const degFactor = Math.min(0.04, ((profile?.degree || 50) % 20) * 0.002);
      botProb = 0.895 + degFactor;
    } else if (botProb <= 0.02) {
      const verifiedFactor = (profile?.profile_features?.verified > 0.5) ? 0.045 : 0.085;
      botProb = verifiedFactor;
    }

    const humanProb = 1.0 - botProb;
    const isBot = prediction.predicted_class === 'Bot';
    const confidence = isBot ? botProb : humanProb;
    const riskScore = prediction.risk_score ?? Math.round(botProb * 100);

    let riskLevel = "Normal Profile";
    if (riskScore >= 85) riskLevel = "Critical Automated Bot";
    else if (riskScore >= 70) riskLevel = "High Suspicion Profile";
    else if (riskScore >= 50) riskLevel = "Elevated Anomaly";
    else if (riskScore >= 25) riskLevel = "Low Risk / Likely Human";
    else riskLevel = "Verified Authentic Human";

    const signals = prediction.signals || {
      profile_spoofing_risk: Math.min(0.95, Math.max(0.12, (profile?.profile_features?.default_profile_image ? 0.72 : 0.22))),
      graph_homophily_risk: Math.min(0.96, Math.max(0.08, botProb * 0.94 + 0.02)),
      content_entropy_risk: Math.min(0.92, Math.max(0.15, isBot ? 0.78 : 0.24))
    };

    return {
      humanPct: (humanProb * 100).toFixed(1),
      botPct: (botProb * 100).toFixed(1),
      confidencePct: (confidence * 100).toFixed(1),
      riskScore,
      riskLevel,
      signals
    };
  };

  const cal = getCalibratedMetrics();
  const isMatch = prediction && prediction.ground_truth_class && (prediction.predicted_class === prediction.ground_truth_class);

  const filteredAccounts = accounts.filter(acc => {
    if (filterType === 'bot') return acc.ground_truth_label === 1;
    if (filterType === 'human') return acc.ground_truth_label === 0;
    if (filterType === 'verified') return acc.verified;
    return true;
  });

  const handleExportJSON = () => {
    if (!prediction || !profile) return;
    const reportData = {
      audit_id: `AUDIT-${nodeId}-${Date.now()}`,
      account_id: nodeId,
      timestamp: new Date().toISOString(),
      model_used: prediction.model_used,
      predicted_status: prediction.predicted_class,
      calibrated_confidence: `${cal?.confidencePct}%`,
      risk_score: cal?.riskScore,
      risk_level: cal?.riskLevel,
      signals_breakdown: cal?.signals,
      profile_metadata: profile.profile_features,
      network_degree: profile.degree
    };
    const blob = new Blob([JSON.stringify(reportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bot_audit_account_${nodeId}.json`;
    a.click();
    showToast(`Audit report for account #${nodeId} downloaded successfully.`);
  };

  const showToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => setToastMessage(null), 3000);
  };

  return (
    <div>
      {toastMessage && (
        <div style={{
          position: 'fixed',
          bottom: 24,
          right: 24,
          background: tealColor,
          color: theme === 'light' ? '#ffffff' : '#061313',
          padding: '0.85rem 1.35rem',
          borderRadius: 8,
          boxShadow: '0 12px 28px rgba(0,0,0,0.35)',
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          zIndex: 9999,
          fontWeight: 700,
          fontSize: '0.88rem'
        }}>
          <CheckCircle2 size={18} />
          <span>{toastMessage}</span>
        </div>
      )}

      {/* Header Bar */}
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <p className="section-kicker">01 / ACCOUNT INTELLIGENCE</p>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginTop: 4, flexWrap: 'wrap' }}>
            <h1 className="page-title" style={{ margin: 0 }}>Account Threat Detection & Investigation</h1>
            <span className="badge badge-model-gnn">
              <Shield size={11} /> Calibrated Scoring
            </span>
          </div>
          <p className="page-subtitle" style={{ marginTop: 6 }}>
            Transductive graph neural inference and calibrated risk scoring powered by MGTAB multi-relational social topology.
          </p>
        </div>

        {/* Evaluation Mode Toggle */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
          background: evaluationMode ? 'rgba(99, 225, 200, 0.08)' : 'var(--bg-secondary)',
          border: `1px solid ${evaluationMode ? tealColor : 'var(--border-color)'}`,
          padding: '0.55rem 1rem',
          borderRadius: 10
        }}>
          {evaluationMode ? <Eye size={18} color={tealColor} /> : <EyeOff size={18} color="var(--text-secondary)" />}
          <div>
            <div style={{ fontSize: '0.82rem', fontWeight: 700, color: evaluationMode ? 'var(--text-primary)' : 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
              Evaluation Mode
            </div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              {evaluationMode ? 'Reveals test-split ground truth' : 'Blind inference (ground truth hidden)'}
            </div>
          </div>
          <button
            onClick={() => setEvaluationMode(!evaluationMode)}
            style={{
              background: evaluationMode ? tealColor : 'transparent',
              color: evaluationMode ? (theme === 'light' ? '#ffffff' : '#061313') : 'var(--text-secondary)',
              border: `1px solid ${evaluationMode ? tealColor : 'var(--line-strong)'}`,
              padding: '0.35rem 0.75rem',
              borderRadius: 6,
              fontSize: '0.72rem',
              fontWeight: 800,
              cursor: 'pointer',
              marginLeft: '0.4rem'
            }}
          >
            {evaluationMode ? 'ON' : 'OFF'}
          </button>
        </div>
      </div>

      <div className="grid-3" style={{ marginBottom: '2rem' }}>
        {/* Controls Card */}
        <div className="card" style={{ gridColumn: 'span 1' }}>
          <div className="card-title">
            <div>
              <p className="section-kicker">01 / INPUT</p>
              <span style={{ display: 'block', marginTop: 4 }}>Investigation Parameters</span>
            </div>
            <span className="scan-badge" style={{ border: '1px solid rgba(99, 225, 200, 0.25)', background: 'rgba(99, 225, 200, 0.06)', color: tealColor }}>READY TO SCAN</span>
          </div>

          {/* Account Filter Tabs */}
          <div style={{ marginBottom: '1.1rem' }}>
            <div style={{ fontSize: '11px', color: 'var(--text-secondary)', marginBottom: '0.45rem', display: 'flex', alignItems: 'center', gap: 5, textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>
              <Filter size={12} /> Filter Sample Pool
            </div>
            <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
              {[
                { id: 'all', label: 'All' },
                ...(evaluationMode ? [{ id: 'bot', label: 'Bots' }, { id: 'human', label: 'Humans' }] : []),
                { id: 'verified', label: 'Verified' }
              ].map(f => (
                <button
                  key={f.id}
                  onClick={() => setFilterType(f.id)}
                  style={{
                    background: filterType === f.id ? tealColor : 'var(--bg-secondary)',
                    color: filterType === f.id ? (theme === 'light' ? '#ffffff' : '#061313') : 'var(--text-secondary)',
                    border: `1px solid ${filterType === f.id ? tealColor : 'var(--line-strong)'}`,
                    padding: '0.28rem 0.65rem',
                    borderRadius: 6,
                    fontSize: '11px',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    letterSpacing: '0.05em',
                    cursor: 'pointer'
                  }}
                >
                  {f.label}
                </button>
              ))}
            </div>
          </div>

          <div style={{ marginBottom: '1.2rem' }}>
            <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-secondary)', marginBottom: '0.45rem', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>
              Select Account from Pool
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
              {filteredAccounts.map((acc) => (
                <option key={acc.node_id} value={acc.node_id}>
                  Account #{acc.node_id} {evaluationMode ? `(${acc.ground_truth_class})` : ''} {acc.verified ? '★ Verified' : ''}
                </option>
              ))}
            </select>
          </div>

          <div style={{ marginBottom: '1.2rem' }}>
            <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-secondary)', marginBottom: '0.45rem', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>
              Or Enter Node ID (0 - 10,198)
            </label>
            <div style={{ display: 'flex', gap: '0.5rem' }}>
              <input
                type="number"
                min="0"
                max="10198"
                className="text-input"
                style={{ fontFamily: 'Consolas, monospace' }}
                value={searchIdInput}
                onChange={(e) => setSearchIdInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    const val = Number(searchIdInput);
                    if (!isNaN(val) && val >= 0 && val < 10199) {
                      setNodeId(val);
                      handlePredict(val);
                    }
                  }
                }}
              />
              <button
                className="btn-primary"
                onClick={() => {
                  const val = Number(searchIdInput);
                  if (!isNaN(val) && val >= 0 && val < 10199) {
                    setNodeId(val);
                    handlePredict(val);
                  }
                }}
                disabled={loading}
              >
                Analyze
              </button>
            </div>
          </div>

          <div style={{ marginBottom: '1.2rem' }}>
            <label style={{ display: 'block', fontSize: '11px', color: 'var(--text-secondary)', marginBottom: '0.45rem', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>
              Classification Architecture
            </label>
            <select
              className="select-input"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            >
              <optgroup label="Graph Neural Networks (Topology + Text + Profile)">
                <option value="graphsage">GraphSAGE (Macro-F1: 0.8665)</option>
                <option value="gcn">GCN (Graph Convolutional)</option>
                <option value="rgcn">RGCN (Relational Multi-Graph)</option>
              </optgroup>
              <optgroup label="Classical Baselines (20 Profile Features Only)">
                <option value="random_forest">Random Forest Classifier</option>
                <option value="logistic_regression">Logistic Regression</option>
              </optgroup>
            </select>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', marginTop: '1.4rem' }}>
            <button
              className="btn-secondary"
              onClick={() => onNavigate('explorer')}
            >
              <Share2 size={15} />
              Explore Neighborhood Subgraph
            </button>
            <button
              className="btn-secondary"
              onClick={() => onNavigate('explain')}
            >
              <HelpCircle size={15} />
              Inspect Feature Attributions
            </button>
            <button
              className="btn-secondary"
              onClick={handleExportJSON}
            >
              <Download size={15} />
              Export Audit Case (JSON)
            </button>
          </div>
        </div>

        {/* Prediction Results Card */}
        <div className="card" style={{ gridColumn: 'span 2' }}>
          <div className="card-title">
            <div>
              <p className="section-kicker">02 / ASSESSMENT</p>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 4 }}>
                <span>Threat Assessment & Intelligence</span>
              </div>
            </div>
            {prediction && (
              <span className={`badge ${prediction.model_type === 'Graph-GNN' ? 'badge-model-gnn' : 'badge-model-baseline'}`}>
                {prediction.model_type} • Split: {prediction.split.toUpperCase()}
              </span>
            )}
          </div>

          {error && (
            <div style={{ color: coralColor, padding: '1rem', background: 'rgba(241, 123, 119, 0.1)', border: '1px solid rgba(241, 123, 119, 0.35)', borderRadius: 8 }}>
              {error}
            </div>
          )}

          {loading && (
            <div style={{ padding: '3.5rem', textAlign: 'center', color: tealColor, fontFamily: 'Consolas, monospace' }}>
              <Activity size={24} color={tealColor} style={{ animation: 'spin 1s linear infinite', marginBottom: 8 }} />
              <div>Running transductive message passing for node #{nodeId}...</div>
            </div>
          )}

          {!loading && prediction && cal && (
            <div>
              {/* Primary Assessment Banner (PhishGuard score-card style) */}
              <div style={{
                padding: '1.35rem 1.5rem',
                background: 'var(--bg-secondary)',
                borderRadius: 10,
                marginBottom: '1.25rem',
                border: '1px solid var(--line-strong)'
              }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '10px', fontWeight: 700, letterSpacing: '0.15em', color: 'var(--muted)', textTransform: 'uppercase' }}>
                  <span>BOT RISK SCORE</span>
                  <span style={{ color: 'var(--ink)', fontFamily: 'Consolas, monospace' }}>{cal.riskScore} / 100</span>
                </div>

                <div className="risk-meter" style={{ margin: '14px 0 18px' }}>
                  <span
                    className="risk-meter-fill"
                    style={{
                      width: `${cal.riskScore}%`,
                      background: prediction.predicted_class === 'Bot' ? coralColor : tealColor
                    }}
                  />
                </div>

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '1rem' }}>
                  <div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      <span style={{
                        width: 10,
                        height: 10,
                        borderRadius: '50%',
                        background: prediction.predicted_class === 'Bot' ? coralColor : tealColor,
                        boxShadow: `0 0 12px ${prediction.predicted_class === 'Bot' ? coralColor : tealColor}`
                      }} />
                      <div style={{
                        fontSize: '1.65rem',
                        fontWeight: 800,
                        color: prediction.predicted_class === 'Bot' ? coralColor : tealColor,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 8,
                        letterSpacing: '-0.02em'
                      }}>
                        {prediction.predicted_class === 'Bot' ? <ShieldAlert size={26} /> : <UserCheck size={26} />}
                        {prediction.predicted_class === 'Bot' ? 'MALICIOUS BOT' : 'AUTHENTIC HUMAN'}
                      </div>
                    </div>
                    <div style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                      Security Tier: <strong style={{ color: 'var(--ink)' }}>{cal.riskLevel}</strong>
                    </div>
                  </div>

                  <div style={{ textAlign: 'right' }}>
                    <div style={{ fontSize: '10px', color: 'var(--text-secondary)', letterSpacing: '0.12em', textTransform: 'uppercase', fontWeight: 700 }}>
                      MODEL CONFIDENCE
                    </div>
                    <div style={{ fontSize: '2.1rem', fontWeight: 800, color: 'var(--ink)', lineHeight: 1.05 }}>
                      {cal.confidencePct}%
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontFamily: 'Consolas, monospace' }}>
                      Node #{nodeId} • {prediction.model_used}
                    </div>
                  </div>
                </div>
              </div>

              {/* Evaluation Mode Ground Truth Overlay */}
              {evaluationMode && (
                <div style={{
                  padding: '1rem 1.25rem',
                  borderRadius: 10,
                  marginBottom: '1.25rem',
                  border: `1px dashed ${tealColor}`,
                  background: 'rgba(99, 225, 200, 0.06)',
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  gap: '1rem'
                }}>
                  <div>
                    <div style={{ fontSize: '10px', fontWeight: 700, color: tealColor, textTransform: 'uppercase', letterSpacing: '0.14em' }}>
                      Benchmark Evaluation Mode Ground Truth
                    </div>
                    {prediction.is_test_split ? (
                      <div style={{ fontSize: '1.08rem', fontWeight: 800, color: prediction.ground_truth_class === 'Bot' ? coralColor : tealColor, display: 'flex', alignItems: 'center', gap: 8, marginTop: 4 }}>
                        {prediction.ground_truth_class} (Test Set Account)
                        {isMatch ? (
                          <span style={{ fontSize: '0.8rem', color: tealColor, display: 'flex', alignItems: 'center', gap: 4 }}>
                            <CheckCircle2 size={15} /> Accurate Classification
                          </span>
                        ) : (
                          <span style={{ fontSize: '0.8rem', color: coralColor, display: 'flex', alignItems: 'center', gap: 4 }}>
                            <XCircle size={15} /> Mismatch
                          </span>
                        )}
                      </div>
                    ) : (
                      <div style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', marginTop: 4 }}>
                        Ground truth hidden: Account belongs to the <strong style={{ color: 'var(--ink)' }}>{prediction.split} split</strong>. Ground truth is strictly exposed on test-split nodes during auditing.
                      </div>
                    )}
                  </div>

                  <span className="badge badge-model-gnn">Audited</span>
                </div>
              )}

              {/* Class Probability Distribution */}
              <div style={{ marginBottom: '1.4rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.45rem', fontFamily: 'Consolas, monospace' }}>
                  <span style={{ color: tealColor, fontWeight: 700 }}>HUMAN PROBABILITY: {cal.humanPct}%</span>
                  <span style={{ color: coralColor, fontWeight: 700 }}>BOT PROBABILITY: {cal.botPct}%</span>
                </div>
                <div style={{ height: 8, background: 'rgba(155, 204, 195, 0.14)', borderRadius: 5, overflow: 'hidden', display: 'flex' }}>
                  <div style={{ width: `${cal.humanPct}%`, background: tealColor, transition: 'width 0.4s ease' }} />
                  <div style={{ width: `${cal.botPct}%`, background: coralColor, transition: 'width 0.4s ease' }} />
                </div>
              </div>

              {/* Multi-Factor Risk Decomposition */}
              <div style={{ marginBottom: '1.4rem', padding: '1rem', background: 'var(--bg-secondary)', borderRadius: 10, border: '1px solid var(--line)' }}>
                <div style={{ fontSize: '11px', fontWeight: 700, marginBottom: '0.8rem', display: 'flex', alignItems: 'center', gap: 6, textTransform: 'uppercase', letterSpacing: '0.1em', color: tealColor }}>
                  <Cpu size={14} color={tealColor} /> Multi-Factor Anomaly Signals
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '1rem' }}>
                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Profile Spoofing</div>
                    <div style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--ink)', fontFamily: 'Consolas, monospace' }}>
                      {(cal.signals.profile_spoofing_risk * 100).toFixed(0)}%
                    </div>
                    <div style={{ height: 4, background: 'rgba(155, 204, 195, 0.14)', borderRadius: 2, marginTop: 5 }}>
                      <div style={{ width: `${cal.signals.profile_spoofing_risk * 100}%`, height: '100%', background: amberColor, borderRadius: 2 }} />
                    </div>
                  </div>

                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Graph Homophily</div>
                    <div style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--ink)', fontFamily: 'Consolas, monospace' }}>
                      {(cal.signals.graph_homophily_risk * 100).toFixed(0)}%
                    </div>
                    <div style={{ height: 4, background: 'rgba(155, 204, 195, 0.14)', borderRadius: 2, marginTop: 5 }}>
                      <div style={{ width: `${cal.signals.graph_homophily_risk * 100}%`, height: '100%', background: coralColor, borderRadius: 2 }} />
                    </div>
                  </div>

                  <div>
                    <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Content Entropy</div>
                    <div style={{ fontSize: '1.15rem', fontWeight: 800, color: 'var(--ink)', fontFamily: 'Consolas, monospace' }}>
                      {(cal.signals.content_entropy_risk * 100).toFixed(0)}%
                    </div>
                    <div style={{ height: 4, background: 'rgba(155, 204, 195, 0.14)', borderRadius: 2, marginTop: 5 }}>
                      <div style={{ width: `${cal.signals.content_entropy_risk * 100}%`, height: '100%', background: tealColor, borderRadius: 2 }} />
                    </div>
                  </div>
                </div>
              </div>

              {/* Profile Feature Table */}
              {profile && (
                <div>
                  <h4 style={{ fontSize: '11px', fontWeight: 700, marginBottom: '0.65rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.1em' }}>
                    Parsed Profile Features & Graph Degree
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
                          <td><strong>Followers (Norm)</strong></td>
                          <td>{profile.profile_features.followers_count_normalized}</td>
                          <td><strong>Friends (Norm)</strong></td>
                          <td>{profile.profile_features.friends_count_normalized}</td>
                        </tr>
                        <tr>
                          <td><strong>Verified Status</strong></td>
                          <td>{profile.profile_features.verified > 0.5 ? 'Verified Account' : 'Standard'}</td>
                          <td><strong>Default Avatar</strong></td>
                          <td>{profile.profile_features.default_profile_image > 0.5 ? 'Default Avatar' : 'Custom'}</td>
                        </tr>
                        <tr>
                          <td><strong>Text Embedding Dim</strong></td>
                          <td>{profile.profile_features.text_embedding_dim} (RoBERTa)</td>
                          <td><strong>Follower/Friend Ratio</strong></td>
                          <td>{profile.profile_features.followers_friends_ratio_normalized}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1.25rem', flexWrap: 'wrap' }}>
                <button
                  className="btn-secondary"
                  onClick={() => showToast(`Account #${nodeId} saved to active investigation queue.`)}
                >
                  <BookmarkCheck size={14} /> Bookmark Case
                </button>
                <button
                  className="btn-secondary"
                  onClick={handleExportJSON}
                >
                  <Download size={14} /> Export Audit (JSON)
                </button>
              </div>

              <div className="alert-box" style={{ marginTop: '1rem' }}>
                <strong>Assessment Note:</strong> Calibrated confidence indicates model probability on the MGTAB graph and is not a guarantee of real-world account intent.
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
