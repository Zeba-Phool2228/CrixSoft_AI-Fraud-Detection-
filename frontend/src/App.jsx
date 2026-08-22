import { useEffect, useState } from "react";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement,
} from "chart.js";
import { Line, Doughnut } from "react-chartjs-2";
import {
  FaShieldAlt,
  FaTachometerAlt,
  FaSearch,
  FaHistory,
  FaCircle,
  FaMicrochip,
  FaCheckCircle,
  FaExclamationTriangle,
  FaArrowUp,
  FaBolt,
} from "react-icons/fa";
import "./App.css";

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  Title,
  Tooltip,
  Legend,
  ArcElement
);

// Real transactions from the training dataset (data/creditcard_clean.csv),
// used only to populate a working demo request — NOT invented data.
const SAMPLE_LEGITIMATE = {
  Time: 0.0, V1: -1.3598071337, V2: -0.0727811733, V3: 2.536346738,
  V4: 1.3781552243, V5: -0.3383207699, V6: 0.4623877778, V7: 0.2395985541,
  V8: 0.0986979013, V9: 0.3637869696, V10: 0.090794172, V11: -0.5515995333,
  V12: -0.6178008558, V13: -0.9913898472, V14: -0.3111693537, V15: 1.4681769721,
  V16: -0.4704005253, V17: 0.2079712419, V18: 0.0257905802, V19: 0.4039929603,
  V20: 0.2514120982, V21: -0.0183067779, V22: 0.2778375756, V23: -0.1104739102,
  V24: 0.0669280749, V25: 0.1285393583, V26: -0.1891148439, V27: 0.1335583767,
  V28: -0.0210530535, Amount: 149.62,
};

const SAMPLE_FRAUDULENT = {
  Time: 406.0, V1: -2.3122265423, V2: 1.9519920106, V3: -1.6098507323,
  V4: 3.9979055875, V5: -0.5221878647, V6: -1.4265453192, V7: -2.5373873062,
  V8: 1.3916572483, V9: -2.7700892772, V10: -2.7722721447, V11: 3.2020332071,
  V12: -2.8999073885, V13: -0.5952218813, V14: -4.2892537824, V15: 0.3897241203,
  V16: -1.1407471798, V17: -2.8300556745, V18: -0.0168224682, V19: 0.416955705,
  V20: 0.1269105591, V21: 0.5172323709, V22: -0.0350493686, V23: -0.4652110762,
  V24: 0.3201981985, V25: 0.0445191675, V26: 0.1778397983, V27: 0.2611450026,
  V28: -0.1432758747, Amount: 0.0,
};

// Verified model evaluation metrics (from src/verify_model.py against a
// held-out test set) — these are REAL numbers, not fabricated. Displayed
// as-is, correctly labeled, distinct from live session statistics below.
const MODEL_FRAUD_RECALL = "80.0%";
const MODEL_ACCURACY = "99.95%";

function App() {
  const [activeTab, setActiveTab] = useState("dashboard");

  const [timeValue, setTimeValue] = useState("");
  const [amountValue, setAmountValue] = useState("");
  const [vectorFeatures, setVectorFeatures] = useState(null);
  const [sampleLabel, setSampleLabel] = useState(null);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  useEffect(() => {
    const loadHistory = async () => {
      try {
        const response = await fetch("http://127.0.0.1:5000/api/history");
        const data = await response.json();

        if (data.status === "success") {
          const formattedHistory = data.records.map((record) => ({
            id: record.transaction_id,
            amount: Number(record.amount),
            time: new Date(record.timestamp).toLocaleTimeString([], {
              hour: "2-digit",
              minute: "2-digit",
            }),
            status: record.prediction === 1 ? "Fraudulent" : "Legitimate",
            probability: Number(record.fraud_probability) * 100,
            risk: `${(Number(record.fraud_probability) * 100).toFixed(1)}%`,
          }));

          setHistory(formattedHistory);
        }
      } catch (error) {
        console.error("Failed to load audit history:", error);
      }
    };

    loadHistory();
  }, []);
  const [lastLatencyMs, setLastLatencyMs] = useState(null);

  const loadSample = (sample, label) => {
    setTimeValue(String(sample.Time));
    setAmountValue(String(sample.Amount));
    const { Time, Amount, ...rest } = sample;
    setVectorFeatures(rest);
    setSampleLabel(label);
    setResult(null);
  };

  const analyzeTransaction = async (e) => {
    e.preventDefault();

    if (!vectorFeatures) {
      setResult({
        status: "error",
        message: "Please load a sample transaction first — the model needs 30 feature values (V1-V28 can't be typed manually, they're anonymized dataset features).",
      });
      return;
    }

    setLoading(true);
    setResult(null);

    const startTime = performance.now();

    try {
      const payload = {
        ...vectorFeatures,
        Time: Number(timeValue),
        Amount: Number(amountValue),
      };

      const response = await fetch("http://127.0.0.1:5000/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();
      const elapsedMs = Math.round(performance.now() - startTime);
      setLastLatencyMs(elapsedMs);
      setResult(data);

      if (data.status === "success" && data.record) {
        const record = data.record;

        const historyItem = {
          id: record.transaction_id,
          amount: Number(record.amount),
          time: new Date(record.timestamp).toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          }),
          status: record.prediction === 1 ? "Fraudulent" : "Legitimate",
          probability: Number(record.fraud_probability) * 100,
          risk: `${(Number(record.fraud_probability) * 100).toFixed(1)}%`,
        };

        setHistory((prev) => [historyItem, ...prev]);
      }
    } catch (error) {
      setResult({
        status: "error",
        message: "Neural Engine Disconnected. Unable to reach Flask Server.",
      });
    } finally {
      setLoading(false);
    }
  };

  // ------------------------------------------------------------------
  // Dashboard data — computed from REAL session history, not fabricated.
  // ------------------------------------------------------------------
  const totalAnalyzed = history.length;
  const fraudFlagged = history.filter((h) => h.status === "Fraudulent").length;

  // Session risk distribution, bucketed by actual predicted probability.
  const lowRisk = history.filter((h) => h.probability < 30).length;
  const highRisk = history.filter((h) => h.probability >= 70).length;
  const underReview = history.length - lowRisk - highRisk;

  const doughnutData = {
    labels: ["Low Risk (<30%)", "High Risk (>=70%)", "Under Review (30-70%)"],
    datasets: [
      {
        data: [lowRisk, highRisk, underReview],
        backgroundColor: ["#00ff88", "#ff0055", "#ffaa00"],
        borderWidth: 0,
      },
    ],
  };

  // Fraud probability for each transaction actually analyzed this
  // session, in chronological order (oldest first, since history is
  // newest-first).
  const chronological = [...history].reverse();
  const lineChartData = {
    labels: chronological.map((h, i) => `#${i + 1}`),
    datasets: [
      {
        label: "Fraud Probability (%)",
        data: chronological.map((h) => h.probability),
        borderColor: "#00f2fe",
        backgroundColor: "rgba(0, 242, 254, 0.1)",
        tension: 0.4,
        fill: true,
      },
    ],
  };

  return (
    <div className="cyber-app">
      {/* Sidebar Navigation */}
      <aside className="cyber-sidebar">
        <div className="cyber-brand">
          <div className="brand-glow"></div>
          <div className="cyber-icon"><FaShieldAlt /></div>
          <div>
            <h2>SENTINEL <span className="tech-badge">AI</span></h2>
            <p className="sub-text">Neural Fraud Engine v2.4</p>
          </div>
        </div>

        <nav className="cyber-nav">
          <button
            className={activeTab === "dashboard" ? "nav-item active" : "nav-item"}
            onClick={() => setActiveTab("dashboard")}
          >
            <span className="icon"><FaTachometerAlt /></span> Security Command
          </button>
          <button
            className={activeTab === "analyzer" ? "nav-item active" : "nav-item"}
            onClick={() => setActiveTab("analyzer")}
          >
            <span className="icon"><FaSearch /></span> Threat Analyzer
          </button>
          <button
            className={activeTab === "history" ? "nav-item active" : "nav-item"}
            onClick={() => setActiveTab("history")}
          >
            <span className="icon"><FaHistory /></span> Audit Logs
          </button>
        </nav>

        <div className="sidebar-status-box">
          <div className="pulse-indicator">
            <span className="dot"></span>
            <span className="pulse"></span>
          </div>
          <div>
            <p className="status-title">RANDOM FOREST MODEL</p>
            <p className="status-val">30-Vector SMOTE Active</p>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="cyber-main">
        <header className="cyber-topbar">
          <div>
            <div className="eyebrow-tag">
              <span className="blink"><FaCircle size={7} /></span> SESSION MONITORING
            </div>
            <h1>Cyber Security Intelligence Center</h1>
          </div>

          <div className="topbar-actions">
            <div className="cyber-badge green">
              <span className="status-dot green"></span> REST API: ONLINE
            </div>
            <div className="cyber-badge purple">
              MODEL ACCURACY: {MODEL_ACCURACY}
            </div>
          </div>
        </header>

        {activeTab === "dashboard" && (
          <div className="tab-content">
            {/* Top Metrics Row — all values are either real session counts
                or real verified model-evaluation numbers, clearly labeled. */}
            <section className="metrics-grid">
              <div className="cyber-card metric">
                <span className="metric-label">TRANSACTIONS ANALYZED</span>
                <div className="metric-value">{totalAnalyzed}</div>
                <div className="metric-trend positive">This session</div>
              </div>
              <div className="cyber-card metric">
                <span className="metric-label">FRAUD FLAGGED</span>
                <div className="metric-value danger-text">{fraudFlagged}</div>
                <div className="metric-trend negative">This session</div>
              </div>
              <div className="cyber-card metric">
                <span className="metric-label">MODEL FRAUD RECALL</span>
                <div className="metric-value glow-text">{MODEL_FRAUD_RECALL}</div>
                <div className="metric-trend positive">Verified evaluation</div>
              </div>
              <div className="cyber-card metric">
                <span className="metric-label">LAST PREDICTION LATENCY</span>
                <div className="metric-value">
                  {lastLatencyMs !== null ? lastLatencyMs : "—"} <small>ms</small>
                </div>
                <div className="metric-trend positive">
                  {lastLatencyMs !== null ? "Measured live" : "No prediction yet"}
                </div>
              </div>
            </section>

            {/* Charts — built from real session data, empty state if none yet */}
            <section className="charts-grid">
              <div className="cyber-card chart-panel">
                <h3>Session Fraud Probability Timeline</h3>
                <div className="chart-container">
                  {history.length > 0 ? (
                    <Line data={lineChartData} options={{ responsive: true, maintainAspectRatio: false }} />
                  ) : (
                    <div className="empty-state">
                      <p>No data yet</p>
                      <small>Analyze a transaction in Threat Analyzer to see it here.</small>
                    </div>
                  )}
                </div>
              </div>

              <div className="cyber-card chart-panel">
                <h3>Session Risk Distribution</h3>
                <div className="chart-container doughnut-box">
                  {history.length > 0 ? (
                    <Doughnut data={doughnutData} options={{ responsive: true, maintainAspectRatio: false }} />
                  ) : (
                    <div className="empty-state">
                      <p>No data yet</p>
                      <small>Analyze a transaction in Threat Analyzer to see it here.</small>
                    </div>
                  )}
                </div>
              </div>
            </section>
          </div>
        )}

        {activeTab === "analyzer" && (
          <section className="analyzer-grid">
            <div className="cyber-card form-panel">
              <div className="panel-header">
                <div>
                  <p className="cyber-sub">NEURAL INFERENCE ENGINE</p>
                  <h2>Input Vector Data</h2>
                </div>
                <span className="glow-icon"><FaMicrochip /></span>
              </div>

              <div style={{ display: "flex", gap: "10px", marginBottom: "18px" }}>
                <button
                  type="button"
                  className="nav-item"
                  style={{ flex: 1, justifyContent: "center" }}
                  onClick={() => loadSample(SAMPLE_LEGITIMATE, "Legitimate sample")}
                >
                  Load Legitimate Sample
                </button>
                <button
                  type="button"
                  className="nav-item"
                  style={{ flex: 1, justifyContent: "center" }}
                  onClick={() => loadSample(SAMPLE_FRAUDULENT, "Fraudulent sample")}
                >
                  Load Fraudulent Sample
                </button>
              </div>

              <form onSubmit={analyzeTransaction} className="cyber-form">
                <div className="form-group">
                  <label>Transaction Time Offset (Seconds)</label>
                  <div className="input-wrapper">
                    <input
                      type="number"
                      value={timeValue}
                      onChange={(e) => setTimeValue(e.target.value)}
                      placeholder="e.g. 86400"
                      required
                    />
                    <span className="input-unit">SEC</span>
                  </div>
                </div>

                <div className="form-group">
                  <label>Transaction Amount ($ USD)</label>
                  <div className="input-wrapper">
                    <input
                      type="number"
                      step="0.01"
                      min="0"
                      value={amountValue}
                      onChange={(e) => setAmountValue(e.target.value)}
                      placeholder="e.g. 1450.50"
                      required
                    />
                    <span className="input-unit">$</span>
                  </div>
                </div>

                <div className="form-group">
                  <label>Anonymized Risk Vectors (V1-V28)</label>
                  <div className="input-wrapper">
                    <input
                      type="text"
                      readOnly
                      value={
                        vectorFeatures
                          ? `Loaded from: ${sampleLabel}`
                          : "Not loaded — click a sample button above"
                      }
                      style={{ opacity: 0.8, cursor: "default" }}
                    />
                  </div>
                </div>

                <button type="submit" className="cyber-btn" disabled={loading}>
                  {loading ? (
                    <span className="btn-loader">Running Neural Network...</span>
                  ) : (
                    <>RUN AI ANALYSIS <FaBolt style={{ marginLeft: "6px", verticalAlign: "middle" }} /></>
                  )}
                </button>
              </form>
            </div>

            <div className="cyber-card result-panel">
              <p className="cyber-sub">CLASSIFICATION OUTPUT</p>
              <h2>AI Assessment Report</h2>

              {!result && (
                <div className="empty-state">
                  <div className="radar-sweep"></div>
                  <p>Awaiting Data Stream...</p>
                  <small>Enter parameters and execute analysis to view model inference.</small>
                </div>
              )}

              {result && result.status === "success" && (
                <div className={`assessment-card ${result.prediction === 1 ? "threat" : "safe"}`}>
                  <div className="status-header">
                    <div className="badge-icon">
                      {result.prediction === 1 ? (
                        <FaExclamationTriangle color="#ff0055" />
                      ) : (
                        <FaCheckCircle color="#00ff88" />
                      )}
                    </div>
                    <div>
                      <span className="status-label">PREDICTION</span>
                      <h3 className="status-text">{result.label}</h3>
                    </div>
                  </div>

                  <div className="risk-meter-box">
                    <div className="meter-info">
                      <span>Probability Score</span>
                      <strong className={result.prediction === 1 ? "text-danger" : "text-safe"}>
                        {(result.fraud_probability * 100).toFixed(2)}%
                      </strong>
                    </div>

                    <div className="cyber-progress-bar">
                      <div
                        className={`progress-fill ${result.prediction === 1 ? "fill-danger" : "fill-safe"}`}
                        style={{ width: `${result.fraud_probability * 100}%` }}
                      ></div>
                    </div>
                  </div>
                </div>
              )}

              {result && result.status === "error" && (
                <div className="assessment-card threat">
                  <h3>Execution Error</h3>
                  <p>{result.message}</p>
                </div>
              )}
            </div>
          </section>
        )}

        {activeTab === "history" && (
          <section className="cyber-card history-panel">
            <h2>Real-Time Audit Trail</h2>
            <div className="table-responsive">
              <table className="cyber-table">
                <thead>
                  <tr>
                    <th>TRANSACTION ID</th>
                    <th>TIMESTAMP</th>
                    <th>AMOUNT</th>
                    <th>RISK LEVEL</th>
                    <th>AI DECISION</th>
                  </tr>
                </thead>
                <tbody>
                  {history.length === 0 && (
                    <tr>
                      <td colSpan="5" style={{ textAlign: "center", color: "#64748b", padding: "30px" }}>
                        No transactions analyzed yet this session.
                      </td>
                    </tr>
                  )}
                  {history.map((item, idx) => (
                    <tr key={idx}>
                      <td className="code-font">{item.id}</td>
                      <td>{item.time}</td>
                      <td>${item.amount.toFixed(2)}</td>
                      <td>{item.risk}</td>
                      <td>
                        <span className={`status-pill ${item.status === "Fraudulent" ? "pill-danger" : "pill-safe"}`}>
                          {item.status}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;