import React, { useState } from 'react';
import Navbar from './components/Navbar';
import Overview from './pages/Overview';
import Detection from './pages/Detection';
import GraphExplorer from './pages/GraphExplorer';
import Comparison from './pages/Comparison';
import Explainability from './pages/Explainability';
import './styles/theme.css';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [selectedNodeId, setSelectedNodeId] = useState(42);

  return (
    <div className="app-container">
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} />
      
      <main className="main-content">
        {activeTab === 'overview' && (
          <Overview onNavigate={setActiveTab} />
        )}
        {activeTab === 'detection' && (
          <Detection
            onSelectAccount={setSelectedNodeId}
            onNavigate={setActiveTab}
          />
        )}
        {activeTab === 'explorer' && (
          <GraphExplorer
            selectedNodeId={selectedNodeId}
            onSelectNode={setSelectedNodeId}
          />
        )}
        {activeTab === 'comparison' && (
          <Comparison />
        )}
        {activeTab === 'explain' && (
          <Explainability
            selectedNodeId={selectedNodeId}
            onSelectNode={setSelectedNodeId}
          />
        )}
      </main>

      <footer style={{
        backgroundColor: '#090d16',
        borderTop: '1px solid #27354f',
        padding: '1.25rem 2rem',
        textAlign: 'center',
        color: '#64748b',
        fontSize: '0.825rem'
      }}>
        <div>Fake Profile (Bot) Detection via Graph Neural Networks • Portfolio & Learning Research Project</div>
        <div style={{ marginTop: '0.25rem' }}>
          MGTAB Benchmark Dataset (CC BY-NC-ND 4.0) • PyTorch Geometric, FastAPI, React & Vite
        </div>
      </footer>
    </div>
  );
}

