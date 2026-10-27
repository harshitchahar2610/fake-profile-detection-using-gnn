import React from 'react';
import { LayoutDashboard, UserCheck, Share2, BarChart2, HelpCircle } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab }) {
  const tabs = [
    { id: 'overview', label: 'Overview', icon: LayoutDashboard },
    { id: 'detection', label: 'Account Detection', icon: UserCheck },
    { id: 'explorer', label: 'Graph Explorer', icon: Share2 },
    { id: 'comparison', label: 'Model Benchmark', icon: BarChart2 },
    { id: 'explain', label: 'Explainability', icon: HelpCircle }
  ];

  return (
    <nav className="navbar">
      <div className="nav-brand">
        <div className="stat-icon" style={{ width: 36, height: 36 }}>
          <Share2 size={20} />
        </div>
        <div>
          <span>GNN Bot Detection</span>
          <span className="brand-badge" style={{ marginLeft: 8 }}>MGTAB</span>
        </div>
      </div>

      <div className="nav-links">
        {tabs.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              className={`nav-btn ${isActive ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              <Icon size={16} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}

