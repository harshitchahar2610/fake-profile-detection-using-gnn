import React, { useState, useEffect, useRef } from 'react';
import { api } from '../services/api';
import { Share2, ZoomIn, ZoomOut, RotateCcw, Info } from 'lucide-react';

const RELATION_COLORS = {
  followers: '#6366f1',
  friends: '#38bdf8',
  mention: '#10b981',
  reply: '#f59e0b',
  quoted: '#ec4899',
  url: '#8b5cf6',
  hashtag: '#14b8a6'
};

export default function GraphExplorer({ selectedNodeId, onSelectNode }) {
  const [nodeId, setNodeId] = useState(selectedNodeId || 42);
  const [maxNeighbors, setMaxNeighbors] = useState(20);
  const [graphData, setGraphData] = useState(null);
  const [hoveredNode, setHoveredNode] = useState(null);
  const [loading, setLoading] = useState(false);
  const canvasRef = useRef(null);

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

    // Position center node in middle
    const positions = {};
    positions[graphData.center_node] = { x: centerX, y: centerY };

    // Arrange neighbor nodes in concentric circle with subtle jitter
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
      ctx.strokeStyle = RELATION_COLORS[e.relation_type] || '#475569';
      ctx.lineWidth = 1.5;
      ctx.globalAlpha = 0.45;
      ctx.stroke();
    });

    ctx.globalAlpha = 1.0;

    // Draw Nodes
    nodes.forEach((n) => {
      const pos = positions[n.id];
      if (!pos) return;

      const isCenter = n.id === graphData.center_node;
      const isBot = n.class_name === 'Bot';
      const nodeRadius = isCenter ? 18 : 10;

      // Outer glow for target node
      if (isCenter) {
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, nodeRadius + 6, 0, 2 * Math.PI);
        ctx.strokeStyle = '#6366f1';
        ctx.lineWidth = 3;
        ctx.stroke();
      }

      ctx.beginPath();
      ctx.arc(pos.x, pos.y, nodeRadius, 0, 2 * Math.PI);
      ctx.fillStyle = isBot ? '#f43f5e' : '#38bdf8';
      ctx.fill();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.stroke();

      // Label text
      ctx.fillStyle = '#f8fafc';
      ctx.font = isCenter ? 'bold 12px sans-serif' : '10px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`#${n.id}`, pos.x, pos.y + nodeRadius + 14);
    });

  }, [graphData]);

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
      <div className="page-header">
        <h1 className="page-title">Relational Graph Explorer</h1>
        <p className="page-subtitle">
          Interactive neighborhood topology visualizer revealing multi-relational social connections.
        </p>
      </div>

      <div className="card" style={{ marginBottom: '1.5rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
            <span style={{ fontSize: '0.9rem', color: '#94a3b8' }}>Target Account:</span>
            <input
              type="number"
              className="text-input"
              style={{ width: 120 }}
              value={nodeId}
              onChange={(e) => setNodeId(Number(e.target.value))}
            />
            <span style={{ fontSize: '0.9rem', color: '#94a3b8' }}>Max Neighbors:</span>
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
          <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap' }}>
            {Object.entries(RELATION_COLORS).slice(0, 4).map(([rel, col]) => (
              <div key={rel} style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: '0.75rem', color: '#94a3b8' }}>
                <div style={{ width: 12, height: 3, backgroundColor: col, borderRadius: 2 }} />
                <span>{rel}</span>
              </div>
            ))}
            <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: '0.75rem' }}>
              <div style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: '#38bdf8' }} />
              <span style={{ color: '#38bdf8' }}>Human</span>
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: '0.75rem' }}>
              <div style={{ width: 8, height: 8, borderRadius: '50%', backgroundColor: '#f43f5e' }} />
              <span style={{ color: '#f43f5e' }}>Bot</span>
            </div>
          </div>
        </div>
      </div>

      {/* Canvas Subgraph */}
      <div className="card" style={{ padding: '0.5rem', background: '#070b13', position: 'relative' }}>
        {loading && (
          <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', color: '#94a3b8' }}>
            Extracting neighborhood subgraph...
          </div>
        )}
        <canvas
          ref={canvasRef}
          width={1100}
          height={550}
          style={{ width: '100%', height: 'auto', display: 'block', cursor: 'pointer' }}
          onClick={handleCanvasClick}
        />
        <div style={{ padding: '0.5rem 1rem', fontSize: '0.8rem', color: '#64748b', display: 'flex', justifyContent: 'space-between' }}>
          <span>Tip: Click on any neighboring node in the canvas to pivot the neighborhood graph to that account.</span>
          {graphData && (
            <span>Showing {graphData.total_nodes} nodes, {graphData.total_edges} multi-relational edges</span>
          )}
        </div>
      </div>
    </div>
  );
}

