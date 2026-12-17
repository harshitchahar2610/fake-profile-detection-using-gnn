import React from 'react';
import { LayoutDashboard, UserCheck, Share2, BarChart2, HelpCircle, Sun, Moon, Shield } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab, theme, toggleTheme }) {
  const tabs = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'detection', label: 'Detection', icon: UserCheck },
    { id: 'explorer', label: 'Graph', icon: Share2 },
    { id: 'comparison', label: 'Benchmark', icon: BarChart2 },
    { id: 'explain', label: 'Explain', icon: HelpCircle }
  ];

  return (
    <header className="navbar">
      <div className="nav-brand" onClick={() => setActiveTab('overview')}>
        <span className="brand-mark" aria-hidden="true">
          <Shield size={19} />
        </span>
        <span className="brand-title-stack">
          <strong>GraphGuard</strong>
          <small>Fake Profile GNN Detector</small>
        </span>
        <span className="brand-badge">MGTAB</span>
      </div>

      <div className="nav-right">
        <nav className="nav-links" aria-label="Primary navigation">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                className={`nav-btn ${isActive ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={14} />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="local-status" aria-label="Local analysis status">
          <span className="status-dot" aria-hidden="true"></span>
          <span>Local GNN</span>
        </div>

        <button
          className="theme-toggle-btn"
          onClick={toggleTheme}
          title={`Switch to ${theme === 'dark' ? 'Light' : 'Dark'} theme`}
          aria-label="Toggle light or dark theme"
        >
          {theme === 'dark' ? (
            <>
              <Sun size={13} />
              <span>Light</span>
            </>
          ) : (
            <>
              <Moon size={13} />
              <span>Dark</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}
