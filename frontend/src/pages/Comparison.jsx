import React, { useState, useEffect } from 'react';
import { api } from '../services/api';
import { BarChart, Bar, XAxis, YAxis, Tooltip, CartesianGrid, Legend, ResponsiveContainer } from 'recharts';
import { TrendingUp } from 'lucide-react';

export default function Comparison({ theme = 'dark' }) {
  const [metrics, setMetrics] = useState([]);

  useEffect(() => {
    async function fetchMetrics() {
      try {
        const data = await api.getMetrics();
        setMetrics(data.summary || []);
      } catch (err) {
        console.error("Metrics load failed", err);
      }
    }
    fetchMetrics();
  }, []);

  const tealColor = theme === 'light' ? '#0f9d84' : '#63e1c8';
  const coralColor = theme === 'light' ? '#d64541' : '#f17b77';
  const amberColor = theme === 'light' ? '#c97a16' : '#f2bb65';

  const chartData = metrics.map(m => ({
    name: m.Model.replace('_', ' '),
    macro_f1: m.raw_macro_f1_mean ? +(m.raw_macro_f1_mean * 100).toFixed(2) : 0,
    bot_f1: m.raw_f1_bot_mean ? +(m.raw_f1_bot_mean * 100).toFixed(2) : 0,
    accuracy: m.raw_accuracy_mean ? +(m.raw_accuracy_mean * 100).toFixed(2) : 0,
    type: m.Type
  }));

  const axisColor = theme === 'light' ? '#4b6865' : '#8ea9a6';
  const gridColor = theme === 'light' ? 'rgba(15, 76, 70, 0.12)' : 'rgba(155, 204, 195, 0.12)';
  const tooltipBg = theme === 'light' ? '#ffffff' : '#0d1d1d';
  const tooltipBorder = theme === 'light' ? 'rgba(15, 76, 70, 0.28)' : 'rgba(155, 204, 195, 0.28)';
  const tooltipText = theme === 'light' ? '#0d2221' : '#ecf5f2';

  return (
    <div>
      <div className="page-header">
        <p className="section-kicker">04 / BENCHMARK MATRIX</p>
        <h1 className="page-title">Model Benchmark & Architectural Comparison</h1>
        <p className="page-subtitle">
          Rigorous empirical comparison of Feature-Only Baselines against Graph Neural Networks across 3 fixed random seeds.
        </p>
      </div>

      {/* Benchmark Summary Table */}
      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <div className="card-title">
          <div>
            <p className="section-kicker">EVALUATION METRICS</p>
            <span style={{ display: 'block', marginTop: 4 }}>Empirical Evaluation Results (Mean ± Std Dev)</span>
          </div>
          <span className="badge badge-model-gnn">Test Split (N=1,020)</span>
        </div>

        <div className="table-container">
          <table className="styled-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Type</th>
                <th>Accuracy</th>
                <th>Precision (Bot)</th>
                <th>Recall (Bot)</th>
                <th>Bot F1-Score</th>
                <th>Macro-F1</th>
                <th>ROC-AUC</th>
                <th>PR-AUC</th>
              </tr>
            </thead>
            <tbody>
              {metrics.map((row) => (
                <tr key={row.Model}>
                  <td><strong>{row.Model.replace('_', ' ')}</strong></td>
                  <td>
                    <span className={`badge ${row.Type === 'Graph-GNN' ? 'badge-model-gnn' : 'badge-model-baseline'}`}>
                      {row.Type}
                    </span>
                  </td>
                  <td>{row.Accuracy}</td>
                  <td>{row['Precision (Bot)']}</td>
                  <td>{row['Recall (Bot)']}</td>
                  <td style={{ color: coralColor, fontWeight: 700 }}>{row['F1-Score (Bot)']}</td>
                  <td style={{ color: tealColor, fontWeight: 700 }}>{row['Macro-F1']}</td>
                  <td>{row['ROC-AUC']}</td>
                  <td>{row['PR-AUC']}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Comparative Charts */}
      <div className="grid-2" style={{ marginBottom: '1.5rem' }}>
        <div className="card">
          <div className="card-title">
            <div>
              <p className="section-kicker">F1 METRICS</p>
              <span style={{ display: 'block', marginTop: 4 }}>Macro-F1 & Bot F1-Score Comparison (%)</span>
            </div>
          </div>
          <div style={{ height: 300 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                <XAxis dataKey="name" stroke={axisColor} tick={{ fontSize: 11, fill: axisColor, fontFamily: 'Consolas, monospace' }} angle={-20} textAnchor="end" />
                <YAxis domain={[65, 95]} stroke={axisColor} tick={{ fill: axisColor, fontFamily: 'Consolas, monospace', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: tooltipBg, borderColor: tooltipBorder, borderRadius: 8, fontFamily: 'Consolas, monospace', fontSize: 12 }}
                  itemStyle={{ color: tooltipText }}
                />
                <Legend wrapperStyle={{ paddingTop: 10, fontSize: 12 }} />
                <Bar dataKey="macro_f1" name="Macro-F1 (%)" fill={tealColor} radius={[4, 4, 0, 0]} />
                <Bar dataKey="bot_f1" name="Bot F1 (%)" fill={coralColor} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <div>
              <p className="section-kicker">ACCURACY</p>
              <span style={{ display: 'block', marginTop: 4 }}>Overall Test Accuracy (%)</span>
            </div>
          </div>
          <div style={{ height: 300 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
                <XAxis dataKey="name" stroke={axisColor} tick={{ fontSize: 11, fill: axisColor, fontFamily: 'Consolas, monospace' }} angle={-20} textAnchor="end" />
                <YAxis domain={[75, 95]} stroke={axisColor} tick={{ fill: axisColor, fontFamily: 'Consolas, monospace', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ backgroundColor: tooltipBg, borderColor: tooltipBorder, borderRadius: 8, fontFamily: 'Consolas, monospace', fontSize: 12 }}
                  itemStyle={{ color: tooltipText }}
                />
                <Bar dataKey="accuracy" name="Accuracy (%)" fill={amberColor} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Technical Analysis */}
      <div className="card">
        <p className="section-kicker">ARCHITECTURAL ANALYSIS</p>
        <h3 style={{ fontSize: '1.05rem', fontWeight: 700, margin: '6px 0 0.85rem', display: 'flex', alignItems: 'center', gap: 8, color: 'var(--ink)' }}>
          <TrendingUp size={19} color={tealColor} />
          Technical Synthesis: Why GNNs Outperform Feature-Only Models
        </h3>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.6rem', lineHeight: 1.6 }}>
          <strong style={{ color: 'var(--ink)' }}>1. Information Flow Along Social Topology:</strong> While Random Forest and Gradient Boosting capture non-linear feature interactions well (achieving 84.1% and 85.4% accuracy), they treat each account as an independent, identically distributed (i.i.d.) instance. In social platforms, accounts operate in dense coordinated clusters.
        </p>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '0.6rem', lineHeight: 1.6 }}>
          <strong style={{ color: 'var(--ink)' }}>2. GraphSAGE Inductive Neighborhood Aggregation:</strong> GraphSAGE's localized neighborhood sampling aggregates structural context from connected followers and friends, achieving <strong style={{ color: tealColor }}>89.12% accuracy</strong> and a <strong style={{ color: tealColor }}>0.9537 ROC-AUC</strong>.
        </p>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: 1.6 }}>
          <strong style={{ color: 'var(--ink)' }}>3. Relational Discrimination (RGCN):</strong> RGCN models distinct interaction channels (e.g., distinguishing between bidirectional friendships and unilateral follower edges), providing robustness against profile spoofing.
        </p>
      </div>
    </div>
  );
}
