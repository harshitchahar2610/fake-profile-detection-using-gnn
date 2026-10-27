import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { Users, Share2, Layers, Award, ShieldCheck, AlertTriangle } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend, PieChart, Pie, Cell } from 'recharts';

const CLASS_COLORS = ['#38bdf8', '#f43f5e'];

export default function Overview({ onNavigate }) {
  const [metrics, setMetrics] = useState([]);
  const [homophily, setHomophily] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadData() {
      try {
        const data = await api.getMetrics();
        setMetrics(data.summary || []);
        setHomophily(data.dataset_homophily || null);
      } catch (err) {
        console.error("Failed to load metrics", err);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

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

  return (
    <div>
      <div className="page-header">
        <h1 className="page-title">Fake Profile & Social Bot Detection Benchmark</h1>
        <p className="page-subtitle">
          Graph Neural Networks (GNNs) vs Classical Machine Learning on the Multi-Relational Twitter/X Benchmark (MGTAB).
        </p>
      </div>

      {/* Dataset Statistics Grid */}
      <div className="grid-4" style={{ marginBottom: '2rem' }}>
        <div className="stat-tile">
          <div className="stat-icon"><Users size={24} /></div>
          <div>
            <div className="stat-value">10,199</div>
            <div className="stat-label">Annotated Accounts</div>
          </div>
        </div>

        <div className="stat-tile">
          <div className="stat-icon" style={{ background: 'rgba(56, 189, 248, 0.15)', color: '#38bdf8' }}>
            <Share2 size={24} />
          </div>
          <div>
            <div className="stat-value">1,700,108</div>
            <div className="stat-label">Multi-Relational Edges</div>
          </div>
        </div>

        <div className="stat-tile">
          <div className="stat-icon" style={{ background: 'rgba(16, 185, 129, 0.15)', color: '#10b981' }}>
            <Layers size={24} />
          </div>
          <div>
            <div className="stat-value">7 Relations</div>
            <div className="stat-label">Followers, Friends, etc.</div>
          </div>
        </div>

        <div className="stat-tile">
          <div className="stat-icon" style={{ background: 'rgba(244, 63, 94, 0.15)', color: '#f43f5e' }}>
            <Award size={24} />
          </div>
          <div>
            <div className="stat-value">91.09%</div>
            <div className="stat-label">Network Homophily</div>
          </div>
        </div>
      </div>

      {/* Main Visualizations Grid */}
      <div className="grid-2" style={{ marginBottom: '2rem' }}>
        {/* Model Performance Comparison Chart */}
        <div className="card">
          <div className="card-title">
            <span>Model Performance Comparison (%)</span>
            <span className="badge badge-model-gnn">3 Seeds Mean</span>
          </div>
          <div style={{ height: 280 }}>
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#27354f" />
                  <XAxis dataKey="name" stroke="#94a3b8" tick={{ fontSize: 11 }} interval={0} angle={-15} textAnchor="end" />
                  <YAxis domain={[60, 100]} stroke="#94a3b8" tick={{ fontSize: 12 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#141e33', borderColor: '#334155', borderRadius: 8 }}
                    itemStyle={{ color: '#f8fafc' }}
                  />
                  <Legend wrapperStyle={{ paddingTop: 10 }} />
                  <Bar dataKey="macro_f1" name="Macro-F1 (%)" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="bot_f1" name="Bot Class F1 (%)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', height: '100%', color: '#94a3b8' }}>
                Loading performance metrics...
              </div>
            )}
          </div>
        </div>

        {/* Dataset Class Balance */}
        <div className="card">
          <div className="card-title">
            <span>Ground Truth Class Balance</span>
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
                      <Cell key={`cell-${index}`} fill={CLASS_COLORS[index % CLASS_COLORS.length]} stroke="#141e33" strokeWidth={2} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: '#141e33', borderColor: '#334155', borderRadius: 8 }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div style={{ width: '45%', paddingLeft: '1rem' }}>
              <div style={{ marginBottom: '1rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.85rem', color: '#94a3b8' }}>
                  <div style={{ width: 10, height: 10, borderRadius: 2, background: '#38bdf8' }}></div>
                  <span>Humans (Class 0)</span>
                </div>
                <div style={{ fontSize: '1.25rem', fontWeight: 800, color: '#38bdf8' }}>
                  7,451 accounts (73.1%)
                </div>
              </div>

              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.85rem', color: '#94a3b8' }}>
                  <div style={{ width: 10, height: 10, borderRadius: 2, background: '#f43f5e' }}></div>
                  <span>Bots (Class 1)</span>
                </div>
                <div style={{ fontSize: '1.25rem', fontWeight: 800, color: '#f43f5e' }}>
                  2,748 accounts (26.9%)
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Research Statement & Architectural Takeaways */}
      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <h3 style={{ fontSize: '1.05rem', fontWeight: 700, marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: 8 }}>
          <ShieldCheck size={20} color="#10b981" />
          Benchmark Findings & Key Takeaways
        </h3>
        <p style={{ color: '#94a3b8', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
          • <strong>Graph Structural Edge:</strong> GraphSAGE achieves <strong>89.12% Accuracy</strong> and <strong>0.8665 Macro-F1</strong>, 
          outperforming Logistic Regression (78.92% Macro-F1) and Random Forest (81.10% Macro-F1).
        </p>
        <p style={{ color: '#94a3b8', fontSize: '0.9rem', marginBottom: '0.75rem' }}>
          • <strong>High Network Homophily (91.09%):</strong> Social bot networks display dense preferential attachments—bots follow bots and coordinated groups amplify each other. Neighborhood aggregation provides a strong structural regularizer beyond spoofable profile stats.
        </p>
        <div className="alert-box">
          <strong>Academic & Portfolio Notice:</strong> This benchmark utilizes the peer-reviewed Twitter/X MGTAB graph dataset. 
          Instagram does not have an open multi-relational academic benchmark. The models are validated on Twitter accounts and do not make direct claims on Instagram accounts.
        </div>
      </div>
    </div>
  );
}

