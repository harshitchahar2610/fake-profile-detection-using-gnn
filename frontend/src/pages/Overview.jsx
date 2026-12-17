import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Users, Share2, Layers, Award, ShieldCheck, ArrowRight } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend, PieChart, Pie, Cell } from 'recharts';

export default function Overview({ onNavigate, theme = 'dark' }) {
  const [metrics, setMetrics] = useState([]);
  const [homophily, setHomophily] = useState(null);

  useEffect(() => {
    async function loadData() {
      try {
        const data = await api.getMetrics();
        setMetrics(data.summary || []);
        setHomophily(data.dataset_homophily || null);
      } catch (err) {
        console.error("Failed to load metrics", err);
      }
    }
    loadData();
  }, []);

  const tealColor = theme === 'light' ? '#0f9d84' : '#63e1c8';
  const coralColor = theme === 'light' ? '#d64541' : '#f17b77';
  const amberColor = theme === 'light' ? '#c97a16' : '#f2bb65';
  const CLASS_COLORS = [tealColor, coralColor];

  const classData = [
    { name: 'Authentic Humans', value: 7451, pct: '73.1%' },
    { name: 'Social Bots', value: 2748, pct: '26.9%' }
  ];

  const chartData = metrics.map((m) => ({
    name: m.Model.replace('_', ' '),
    macro_f1: m.raw_macro_f1_mean ? +(m.raw_macro_f1_mean * 100).toFixed(1) : 0,
    bot_f1: m.raw_f1_bot_mean ? +(m.raw_f1_bot_mean * 100).toFixed(1) : 0,
    type: m.Type
  }));

  const axisColor = theme === 'light' ? '#4b6865' : '#8ea9a6';
  const gridColor = theme === 'light' ? 'rgba(15, 76, 70, 0.12)' : 'rgba(155, 204, 195, 0.12)';
  const tooltipBg = theme === 'light' ? '#ffffff' : '#0d1d1d';
  const tooltipBorder = theme === 'light' ? 'rgba(15, 76, 70, 0.28)' : 'rgba(155, 204, 195, 0.28)';
  const tooltipText = theme === 'light' ? '#0d2221' : '#ecf5f2';
  const cellStroke = theme === 'light' ? '#ffffff' : '#0d1d1d';

  return (
    <div>
      {/* Hero matching PhishGuard aesthetic */}
      <section className="hero" aria-labelledby="overview-hero-title">
        <div className="hero-copy">
          <p className="eyebrow">GRAPH NEURAL INTELLIGENCE <span>///</span> MGTAB BENCHMARK</p>
          <h1 id="overview-hero-title">
            Detect fake profiles<br />
            <em>before you trust them.</em>
          </h1>
          <p className="hero-description">
            An explainable Graph Neural Network security benchmark comparing relational message passing against profile-only machine learning classifiers across 10,199 accounts.
          </p>
          <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1.5rem', flexWrap: 'wrap' }}>
            <button className="btn-primary" onClick={() => onNavigate && onNavigate('detection')}>
              Inspect Account <ArrowRight size={15} />
            </button>
            <button className="btn-secondary" onClick={() => onNavigate && onNavigate('explorer')}>
              Explore Social Graph
            </button>
          </div>
        </div>
        <div className="hero-metric" aria-label="Analysis mode">
          <span className="metric-label">INFERENCE MODE</span>
          <strong>TRANSDUCTIVE GNN</strong>
          <span className="metric-line"></span>
          <small>10,199 nodes • 1.7M graph edges</small>
        </div>
      </section>

      {/* Live Telemetry Stat Cards */}
      <div style={{ marginBottom: '2rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '0.9rem' }}>
          <div>
            <p className="section-kicker">LIVE TELEMETRY</p>
            <h2 style={{ fontSize: '1.35rem', fontWeight: 700, marginTop: 4 }}>Dataset Topology Overview</h2>
          </div>
          <span className="badge badge-model-gnn">MGTAB Twitter Benchmark</span>
        </div>

        <div className="grid-4">
          <div className="stat-tile">
            <div className="stat-icon"><Users size={21} /></div>
            <div>
              <div className="stat-value">10,199</div>
              <div className="stat-label">Annotated Accounts</div>
            </div>
          </div>

          <div className="stat-tile tile-coral">
            <div className="stat-icon" style={{ background: 'rgba(241, 123, 119, 0.1)', borderColor: 'rgba(241, 123, 119, 0.35)', color: 'var(--coral)' }}>
              <Share2 size={21} />
            </div>
            <div>
              <div className="stat-value">1,700,108</div>
              <div className="stat-label">Multi-Relational Edges</div>
            </div>
          </div>

          <div className="stat-tile tile-amber">
            <div className="stat-icon" style={{ background: 'rgba(242, 187, 101, 0.1)', borderColor: 'rgba(242, 187, 101, 0.35)', color: 'var(--amber)' }}>
              <Layers size={21} />
            </div>
            <div>
              <div className="stat-value">7 Relations</div>
              <div className="stat-label">Followers, Friends, etc.</div>
            </div>
          </div>

          <div className="stat-tile">
            <div className="stat-icon">
              <Award size={21} />
            </div>
            <div>
              <div className="stat-value">{homophily ? `${(homophily * 100).toFixed(2)}%` : '91.09%'}</div>
              <div className="stat-label">Network Homophily</div>
            </div>
          </div>
        </div>
      </div>

      {/* Main Visualizations Grid */}
      <div className="grid-2" style={{ marginBottom: '1.75rem' }}>
        <div className="card">
          <div className="card-title">
            <div>
              <p className="section-kicker">01 / BENCHMARK</p>
              <span style={{ display: 'block', marginTop: 4 }}>Model Performance Comparison (%)</span>
            </div>
            <span className="badge badge-model-gnn">3 Seeds Mean</span>
          </div>
          <div style={{ height: 280 }}>
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                  <XAxis dataKey="name" stroke={axisColor} tick={{ fontSize: 11, fill: axisColor, fontFamily: 'Consolas, monospace' }} interval={0} angle={-15} textAnchor="end" />
                  <YAxis domain={[60, 100]} stroke={axisColor} tick={{ fontSize: 11, fill: axisColor, fontFamily: 'Consolas, monospace' }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: tooltipBg, borderColor: tooltipBorder, borderRadius: 8, fontFamily: 'Consolas, monospace', fontSize: 12 }}
                    itemStyle={{ color: tooltipText }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 10, fontSize: 12 }} />
                  <Bar dataKey="macro_f1" name="Macro-F1 (%)" fill={tealColor} radius={[4, 4, 0, 0]} />
                  <Bar dataKey="bot_f1" name="Bot Class F1 (%)" fill={coralColor} radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: 'var(--text-secondary)' }}>
                Loading performance metrics...
              </div>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <div>
              <p className="section-kicker">02 / DISTRIBUTION</p>
              <span style={{ display: 'block', marginTop: 4 }}>Ground Truth Class Balance</span>
            </div>
            <span className="badge badge-human">MGTAB Expert Labels</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', height: 280 }}>
            <div style={{ width: '55%', height: '100%' }}>
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={classData}
                    dataKey="value"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={55}
                    outerRadius={85}
                    paddingAngle={4}
                  >
                    {classData.map((_, index) => (
                      <Cell key={`cell-${index}`} fill={CLASS_COLORS[index % CLASS_COLORS.length]} stroke={cellStroke} strokeWidth={2} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: tooltipBg, borderColor: tooltipBorder, borderRadius: 8, fontFamily: 'Consolas, monospace', fontSize: 12 }}
                    itemStyle={{ color: tooltipText }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div style={{ width: '45%', paddingLeft: '1rem' }}>
              <div style={{ marginBottom: '1.15rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  <div style={{ width: 10, height: 10, borderRadius: 2, background: tealColor }}></div>
                  <span>Humans (Class 0)</span>
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 800, color: tealColor, marginTop: 4 }}>
                  7,451 <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', fontWeight: 500 }}>(73.1%)</span>
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.8rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  <div style={{ width: 10, height: 10, borderRadius: 2, background: coralColor }}></div>
                  <span>Bots (Class 1)</span>
                </div>
                <div style={{ fontSize: '1.35rem', fontWeight: 800, color: coralColor, marginTop: 4 }}>
                  2,748 <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)', fontWeight: 500 }}>(26.9%)</span>
                </div>
              </div>

              <div style={{ marginTop: '1.15rem', paddingTop: '0.9rem', borderTop: '1px solid var(--line)', fontSize: '11px', color: 'var(--text-muted)' }}>
                Split: 70% Train • 20% Val • 10% Test
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Research Statement & Architectural Takeaways */}
      <div className="card">
        <p className="section-kicker">03 / ASSESSMENT NOTE</p>
        <h3 style={{ fontSize: '1.1rem', fontWeight: 700, margin: '6px 0 0.85rem', display: 'flex', alignItems: 'center', gap: 8, color: 'var(--ink)' }}>
          <ShieldCheck size={19} color={tealColor} />
          Benchmark Findings & Key Takeaways
        </h3>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem', marginBottom: '0.65rem', lineHeight: 1.6 }}>
          • <strong style={{ color: 'var(--ink)' }}>Graph Structural Edge:</strong> GraphSAGE achieves <strong style={{ color: tealColor }}>89.12% Accuracy</strong> and <strong style={{ color: tealColor }}>0.8665 Macro-F1</strong>, outperforming Logistic Regression (78.92% Macro-F1) and Random Forest (81.10% Macro-F1).
        </p>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem', marginBottom: '0.75rem', lineHeight: 1.6 }}>
          • <strong style={{ color: 'var(--ink)' }}>High Network Homophily (91.09%):</strong> Social bot networks display dense preferential attachments—bots follow bots and coordinated groups amplify each other. Neighborhood aggregation provides a strong structural regularizer beyond spoofable profile stats.
        </p>
        <div className="alert-box">
          <strong>Benchmark Scope Notice:</strong> This system uses the peer-reviewed Twitter/X MGTAB multi-relational graph benchmark. Instagram lacks an open graph benchmark; predictions apply strictly to MGTAB graph accounts.
        </div>
      </div>
    </div>
  );
}
