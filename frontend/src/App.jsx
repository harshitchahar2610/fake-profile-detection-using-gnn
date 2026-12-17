import React, { useState, useEffect } from 'react';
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
  const [theme, setTheme] = useState(() => {
    return localStorage.getItem('app-theme') || 'dark';
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('app-theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    setTheme(prev => prev === 'dark' ? 'light' : 'dark');
  };

  return (
    <div className="app-container">
      <Navbar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        theme={theme}
        toggleTheme={toggleTheme}
      />

      <main className="main-content">
        {activeTab === 'overview' && (
          <Overview onNavigate={setActiveTab} theme={theme} />
        )}
        {activeTab === 'detection' && (
          <Detection
            onSelectAccount={setSelectedNodeId}
            onNavigate={setActiveTab}
            theme={theme}
          />
        )}
        {activeTab === 'explorer' && (
          <GraphExplorer
            selectedNodeId={selectedNodeId}
            onSelectNode={setSelectedNodeId}
            theme={theme}
          />
        )}
        {activeTab === 'comparison' && (
          <Comparison theme={theme} />
        )}
        {activeTab === 'explain' && (
          <Explainability
            selectedNodeId={selectedNodeId}
            onSelectNode={setSelectedNodeId}
            theme={theme}
          />
        )}
      </main>

      <footer className="site-footer">
        <span>GRAPHGUARD / FAKE PROFILE DETECTION USING GNNs</span>
        <span>MGTAB TRANSDUCTIVE BENCHMARK • PYTORCH GEOMETRIC + FASTAPI</span>
      </footer>
    </div>
  );
}
