import React, { useState, useEffect, useCallback } from 'react';
import axios from 'axios';
import { 
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell 
} from 'recharts';

const API_BASE = 'http://localhost:8000/api';

function App() {
  const [transactions, setTransactions] = useState([]);
  const [selectedTx, setSelectedTx] = useState(null);
  const [explanations, setExplanations] = useState(null);
  const [loading, setLoading] = useState(false);

  // Simulate a live feed by generating random transactions
  const generateRandomTransaction = useCallback(async () => {
    // Generate standard normal for V1-V28 (roughly matching scaled data)
    const tx = { time: Date.now() / 1000 };
    for (let i = 1; i <= 28; i++) {
      tx[`v${i}`] = (Math.random() - 0.5) * 2; // Rough approximation
    }
    tx.amount = Math.random() * 500; // Random amount up to $500
    
    // Inject a potentially fraudulent transaction sometimes
    if (Math.random() > 0.8) {
      tx.v1 = -3.0; // Anomalous value
      tx.v2 = 2.5;
      tx.amount = 1500;
    }

    try {
      const res = await axios.post(`${API_BASE}/predict`, tx);
      setTransactions(prev => [res.data, ...prev].slice(0, 50)); // Keep last 50
    } catch (err) {
      console.error("Error predicting:", err);
    }
  }, []);

  useEffect(() => {
    const interval = setInterval(generateRandomTransaction, 5000); // New tx every 5s
    generateRandomTransaction(); // Initial call
    return () => clearInterval(interval);
  }, [generateRandomTransaction]);

  const fetchExplanation = async (txId) => {
    setLoading(true);
    try {
      const res = await axios.get(`${API_BASE}/explain/${txId}`);
      setExplanations(res.data.explanations);
      setSelectedTx(res.data);
    } catch (err) {
      console.error("Error explaining:", err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100 p-8">
      <header className="mb-8 border-b border-slate-700 pb-4">
        <h1 className="text-4xl font-extrabold tracking-tight text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-emerald-400">
          Fraud Sentinel
        </h1>
        <p className="text-slate-400 mt-2">Real-time XGBoost Transaction Monitoring</p>
      </header>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        
        {/* Left Column: Live Feed */}
        <div className="lg:col-span-1 bg-slate-800 rounded-xl p-6 shadow-2xl border border-slate-700 h-[800px] overflow-hidden flex flex-col">
          <h2 className="text-xl font-bold mb-4 flex items-center">
            <span className="w-3 h-3 rounded-full bg-emerald-500 animate-pulse mr-3"></span>
            Live Feed
          </h2>
          <div className="overflow-y-auto flex-1 pr-2 space-y-3">
            {transactions.map(tx => (
              <div 
                key={tx.id} 
                onClick={() => fetchExplanation(tx.id)}
                className={`p-4 rounded-lg cursor-pointer transition-all transform hover:scale-[1.02] ${
                  tx.is_fraud 
                    ? 'bg-rose-900/30 border border-rose-500/50 hover:bg-rose-900/50' 
                    : 'bg-slate-700/50 hover:bg-slate-700'
                }`}
              >
                <div className="flex justify-between items-center mb-2">
                  <span className="text-xs text-slate-400 font-mono">TX-{tx.id.toString().padStart(6, '0')}</span>
                  <span className={`text-xs font-bold px-2 py-1 rounded-full ${
                    tx.is_fraud ? 'bg-rose-500/20 text-rose-400' : 'bg-emerald-500/20 text-emerald-400'
                  }`}>
                    {tx.is_fraud ? 'FRAUD' : 'SAFE'}
                  </span>
                </div>
                <div className="flex justify-between font-medium">
                  <span>${tx.amount.toFixed(2)}</span>
                  <span className="text-slate-300">
                    Prob: {(tx.fraud_probability * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            ))}
            {transactions.length === 0 && (
              <div className="text-slate-500 text-center mt-10 animate-pulse">Waiting for transactions...</div>
            )}
          </div>
        </div>

        {/* Right Column: Analytics & Explanations */}
        <div className="lg:col-span-2 space-y-8">
          
          {/* Gauge / Status Card */}
          <div className="bg-slate-800 rounded-xl p-8 shadow-2xl border border-slate-700 flex flex-col items-center justify-center min-h-[300px]">
            {selectedTx ? (
              <div className="text-center w-full">
                <h3 className="text-2xl font-bold mb-2">Transaction TX-{selectedTx.transaction_id.toString().padStart(6, '0')}</h3>
                <div className="relative w-48 h-48 mx-auto mt-6">
                  {/* Simple CSS Gauge */}
                  <svg className="w-full h-full" viewBox="0 0 36 36">
                    <path
                      className="text-slate-700"
                      strokeWidth="3"
                      stroke="currentColor"
                      fill="none"
                      d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                    />
                    <path
                      className={selectedTx.is_fraud ? "text-rose-500" : "text-emerald-500"}
                      strokeDasharray={`${selectedTx.fraud_probability * 100}, 100`}
                      strokeWidth="3"
                      strokeLinecap="round"
                      stroke="currentColor"
                      fill="none"
                      d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                    />
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center">
                    <span className="text-3xl font-black">{Math.round(selectedTx.fraud_probability * 100)}%</span>
                    <span className="text-xs text-slate-400 uppercase tracking-widest mt-1">Risk</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-center text-slate-500">
                <svg className="w-16 h-16 mx-auto mb-4 opacity-50" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" /></svg>
                <p>Select a transaction from the feed to view its analysis.</p>
              </div>
            )}
          </div>

          {/* SHAP Chart */}
          <div className="bg-slate-800 rounded-xl p-8 shadow-2xl border border-slate-700 min-h-[400px]">
            <h3 className="text-xl font-bold mb-6">SHAP Feature Importance</h3>
            {loading ? (
              <div className="flex justify-center items-center h-64">
                <div className="w-8 h-8 border-4 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
              </div>
            ) : explanations ? (
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={explanations} layout="vertical" margin={{ top: 5, right: 30, left: 20, bottom: 5 }}>
                    <XAxis type="number" hide />
                    <YAxis dataKey="feature" type="category" axisLine={false} tickLine={false} width={100} tick={{ fill: '#94a3b8' }} />
                    <Tooltip 
                      cursor={{ fill: '#334155' }}
                      contentStyle={{ backgroundColor: '#1e293b', border: 'none', borderRadius: '8px', color: '#f8fafc' }}
                    />
                    <Bar dataKey="shap_value" radius={[0, 4, 4, 0]}>
                      {explanations.map((entry, index) => (
                        <Cell key={`cell-${index}`} fill={entry.shap_value > 0 ? '#f43f5e' : '#3b82f6'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
                <div className="flex justify-center gap-6 mt-4 text-xs font-medium">
                  <div className="flex items-center"><span className="w-3 h-3 bg-rose-500 rounded-sm mr-2"></span> Drives Risk Up (Fraud)</div>
                  <div className="flex items-center"><span className="w-3 h-3 bg-blue-500 rounded-sm mr-2"></span> Drives Risk Down (Safe)</div>
                </div>
              </div>
            ) : (
              <div className="flex items-center justify-center h-64 text-slate-500">
                Awaiting transaction selection...
              </div>
            )}
          </div>

        </div>
      </div>
    </div>
  );
}

export default App;
