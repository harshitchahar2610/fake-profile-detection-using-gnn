import React, { useState, useEffect, useRef } from 'react';
import { api } from '../services/api';
import { Eye, EyeOff } from 'lucide-react';

const RELATION_COLORS = {
  followers: '#63e1c8', // Teal
  friends: '#f2bb65',   // Amber
  mention: '#f17b77',   // Coral
  reply: '#8ea9a6',     // Muted Teal Gray
  quoted: '#607b78',    // Dark Slate Teal
  url: '#63e1c8',
  hashtag: '#f2bb65'
};

export default function GraphExplorer({ selectedNodeId, onSelectNode, theme = 'dark' }) {
  const [nodeId, setNodeId] = useState(selectedNodeId || 42);
  const [maxNeighbors, setMaxNeighbors] = useState(20);
  const [evaluationMode, setEvaluationMode] = useState(false);
  const [graphData, setGraphData] = useState(null);
  const [loading, setLoading] = useState(false);
  const canvasRef = useRef(null);

  const tealColor = theme === 'light' ? '#0f9d84' : '#63e1c8';
  const coralColor = theme === 'light' ? '#d64541' : '#f17b77';

  useEffect(() => {
    if (selectedNodeId !== undefined && selectedNodeId !== nodeId) {
      setNodeId(selectedNodeId);
    }
  }, [selectedNodeId]);

  useEffect(() => {
    async function fetchSubgraph() {
      setLoading(true);
      try {
        const data = await api.getGraph(nodeId, maxNeighbors);
        setGraphData(data);
      } catch (err) {
        console.error("Graph fetch failed", err);
      } finally {
        setLoading(false);
      }
    }
    fetchSubgraph();
  }, [nodeId, maxNeighbors]);

  // Canvas Force / Radial Layout Renderer
  useEffect(() => {
    if (!graphData || !canvasRef.current) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const centerX = width / 2;
    const centerY = height / 2;

    ctx.clearRect(0, 0, width, height);

    const nodes = graphData.nodes;
    const edges = graphData.edges;

    const positions = {};
    positions[graphData.center_node] = { x: centerX, y: centerY };

    const neighbors = nodes.filter(n => n.id !== graphData.center_node);
    const radius = Math.min(width, height) * 0.38;

    neighbors.forEach((n, idx) => {
      const angle = (idx / neighbors.length) * 2 * Math.PI;
      const r = radius * (0.8 + (idx % 3) * 0.15);
      positions[n.id] = {
        x: centerX + r * Math.cos(angle),
        y: centerY + r * Math.sin(angle)
      };
    });

    // Draw Edges
    edges.forEach((e) => {
      const p1 = positions[e.source];
      const p2 = positions[e.target];
      if (!p1 || !p2) return;

      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.strokeStyle = RELATION_COLORS[e.relation_type] || '#607b78';
      ctx.lineWidth = 1.5;
      ctx.globalAlpha = theme === 'light' ? 0.65 : 0.55;
      ctx.stroke();
    });

    ctx.globalAlpha = 1.0;

    // Draw Nodes
    nodes.forEach((n) => {
      const pos = positions[n.id];
      if (!pos) return;

      const isCenter = n.id === graphData.center_node;
      const nodeRadius = isCenter ? 18 : 10;

      // Outer halo for target node
      if (isCenter) {
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, nodeRadius + 6, 0, 2 * Math.PI);
        ctx.strokeStyle = tealColor;
        ctx.lineWidth = 2.5;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(pos.x, pos.y, nodeRadius, 0, 2 * Math.PI);

      // Node color: if evaluationMode is true, reveal bot/human ground truth; otherwise neutral teal/slate
      if (evaluationMode) {
        ctx.fillStyle = n.class_name === 'Bot' ? coralColor : tealColor;
      } else {
        ctx.fillStyle = isCenter ? tealColor : (theme === 'light' ? '#5c7c79' : '#2a4d4a');
      }

      ctx.fill();
      ctx.strokeStyle = theme === 'light' ? '#ffffff' : '#071313';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Label text
      ctx.fillStyle = theme === 'light' ? '#0d2221' : '#ecf5f2';
      ctx.font = isCenter ? 'bold 12px Consolas, monospace' : '10px Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`#${n.id}`, pos.x, pos.y + nodeRadius + 15);
    });

  }, [graphData, evaluationMode, theme, tealColor, coralColor]);

  // Click on canvas to select node
  const handleCanvasClick = (e) => {
    if (!graphData || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvasRef.current.width / rect.width);
    const y = (e.clientY - rect.top) * (canvasRef.current.height / rect.height);

    const centerX = canvasRef.current.width / 2;
    const centerY = canvasRef.current.height / 2;
    const radius = Math.min(canvasRef.current.width, canvasRef.current.height) * 0.38;

    const neighbors = graphData.nodes.filter(n => n.id !== graphData.center_node);
    for (let idx = 0; idx < neighbors.length; idx++) {
      const n = neighbors[idx];
      const angle = (idx / neighbors.length) * 2 * Math.PI;
      const r = radius * (0.8 + (idx % 3) * 0.15);
      const nx = centerX + r * Math.cos(angle);
      const ny = centerY + r * Math.sin(angle);

      const dist = Math.hypot(x - nx, y - ny);
      if (dist < 18) {
        setNodeId(n.id);
        if (onSelectNode) onSelectNode(n.id);
        break;
      }
    }
  };

  return (
    <div>
      <div className="page-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <p className="section-kicker">03 / GRAPH TOPOLOGY</p>
          <h1 className="page-title">Relational Graph Explorer</h1>
          <p className="page-subtitle">
            Interactive neighborhood topology visualizer revealing multi-relational social connections.
          </p>
        </div>

        {/* Evaluation Mode Toggle */}
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: '0.75rem',
          background: evaluationMode ? 'rgba(99, 225, 200, 0.08)' : 'var(--bg-secondary)',
          border: `1px solid ${evaluationMode ? 'var(--teal)' : 'var(--border-color)'}`,
          padding: '0.55rem 1rem',
          borderRadius: 10
        }}>
          {evaluationMode ? <Eye size={18} color={tealColor} /> : <EyeOff size={18} color="var(--text-secondary)" />}
          <div>
            <div style={{ fontSize: '0.82rem', fontWeight: 700, color: evaluationMode ? 'var(--text-primary)' : 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
              Evaluation Mode
            </div>
            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
              {evaluationMode ? 'Coloring by ground-truth labels' : 'Coloring by topological identity'}
            </div>
          </div>
          <button
            onClick={() => setEvaluationMode(!evaluationMode)}
            style={{
              background: evaluationMode ? 'var(--teal)' : 'transparent',
              color: evaluationMode ? '#061313' : 'var(--text-secondary)',
              border: `1px solid ${evaluationMode ? 'var(--teal)' : 'var(--line-strong)'}`,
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

      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>Target Node:</span>
            <input
              type="number"
              className="text-input"
              style={{ width: 120, fontFamily: 'Consolas, monospace' }}
              value={nodeId}
              onChange={(e) => setNodeId(Number(e.target.value))}
            />
            <span style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.08em', fontWeight: 700 }}>Max Neighbors:</span>
            <select
              className="select-input"
              style={{ width: 100 }}
              value={maxNeighbors}
              onChange={(e) => setMaxNeighbors(Number(e.target.value))}
            >
              <option value="10">10</option>
              <option value="20">20</option>
              <option value="30">30</option>
              <option value="40">40</option>
            </select>
          </div>

          {/* Relation Colors Legend */}
          <div style={{ display: 'flex', gap: '0.85rem', flexWrap: 'wrap' }}>
            {Object.entries(RELATION_COLORS).slice(0, 5).map(([rel, col]) => (
              <div key={rel} style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '11px', color: 'var(--text-secondary)', fontFamily: 'Consolas, monospace', textTransform: 'uppercase' }}>
                <div style={{ width: 12, height: 3, backgroundColor: col, borderRadius: 2 }} />
                <span>{rel}</span>
              </div>
            ))}
            {evaluationMode && (
              <>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: '11px', fontFamily: 'Consolas, monospace' }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: tealColor }} />
                  <span style={{ color: tealColor }}>True Human</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: '11px', fontFamily: 'Consolas, monospace' }}>
                  <div style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: coralColor }} />
                  <span style={{ color: coralColor }}>True Bot</span>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Canvas Subgraph */}
      <div className="card" style={{ padding: '0.65rem', background: theme === 'light' ? '#f7fbfa' : '#081515', position: 'relative' }}>
        {loading && (
          <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', color: tealColor, fontFamily: 'Consolas, monospace', fontSize: 13 }}>
            Extracting neighborhood subgraph...
          </div>
        )}
        <canvas
          ref={canvasRef}
          width={1100}
          height={540}
          style={{ width: '100%', height: 'auto', display: 'block', cursor: 'pointer' }}
          onClick={handleCanvasClick}
        />
        <div style={{ padding: '0.6rem 1rem', fontSize: '11px', color: 'var(--text-muted)', display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, borderTop: '1px solid var(--line)', fontFamily: 'Consolas, monospace' }}>
          <span>Tip: Click any neighboring node to pivot the subgraph to that account.</span>
          {graphData && (
            <span style={{ color: tealColor }}>Showing {graphData.total_nodes} nodes • {graphData.total_edges} multi-relational edges</span>
          )}
        </div>
      </div>
    </div>
  );
}
