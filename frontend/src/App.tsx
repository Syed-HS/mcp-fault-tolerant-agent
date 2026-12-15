import { useCallback, useEffect, useState } from "react";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

type SyncState = "syncing" | "connected" | "unreachable";

interface ToolMeta {
  name: string;
  description: string;
  access_tier: string;
  requires_approval: boolean;
}

interface ToolCallTrace {
  step: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  ok: boolean;
  latency_ms: number;
  attempts?: number;
  recovered?: boolean;
  recovery_action?: string;
  error_code?: string | null;
  repair_hint?: string | null;
  blocked_by_guardrail?: boolean;
  output_summary?: Record<string, unknown>;
}

interface TraceEvent {
  timestamp: string;
  run_id: string;
  task_id: string;
  model: string;
  mode: string;
  step: number;
  attempt: number;
  tool_name: string;
  arguments: Record<string, unknown>;
  ok: boolean;
  latency_ms: number;
  error_code?: string | null;
  failure_category?: string | null;
  recovery_action: string;
  repair_hint?: string | null;
  blocked_by_guardrail: boolean;
}

interface ChatMessage {
  role: "user" | "assistant";
  text: string;
}

interface BenchmarkSummary {
  total_events: number;
  sqlite_trace_rows: number;
  by_mode: {
    baseline: {
      calls: number;
      ok_calls: number;
      failures: number;
      recovered: number;
      tool_success_rate: number;
      avg_latency_ms: number;
    };
    recovery: {
      calls: number;
      ok_calls: number;
      failures: number;
      recovered: number;
      tool_success_rate: number;
      avg_latency_ms: number;
    };
  };
  by_tool: Array<{
    tool_name: string;
    calls: number;
    ok_calls: number;
    failures: number;
    avg_latency_ms: number;
  }>;
  error_breakdown: Array<{ error_code: string; count: number }>;
}

function toTitleCaseWords(raw: string): string {
  return raw
    .replaceAll("_", " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

function getStructuredToolSpec(toolName: string): string {
  const specs: Record<string, string> = {
    triage_retinal_image:
      "Action: Inspect Single Retinal Scan | Target: Allowed Image Directory | Guardrail: Bounded Retry Enabled",
    run_retinal_batch_eval:
      "Action: Evaluate Retinal Image Manifest | Target: Batch Image Set | Guardrail: Retry And Telemetry Logged",
    query_sqlite_readonly:
      "Action: Run Read Only Select Query | Target: Clinical Scan Tables | Guardrail: Write Statements Blocked",
    upsert_triage_result:
      "Action: Insert Or Update Triage Record | Target: Scan Results Table | Guardrail: Approval Flag Required",
    enqueue_review_item:
      "Action: Queue Scan For Review | Target: Escalation Review Queue | Guardrail: Approval Flag Required",
    search_research_notes:
      "Action: Search Research Protocol Notes | Target: Markdown Notes Corpus | Guardrail: Source Citations Included",
  };

  return (
    specs[toolName] ||
    `Action: Execute ${toTitleCaseWords(toolName)} | Target: Agent Tool Runtime | Guardrail: Schema Validated`
  );
}

function formatRecoveryActionText(action: string): string {
  const formatted = toTitleCaseWords(action || "None");
  return `Action: ${formatted}`;
}

function formatPerToolMetricText(okCalls: number, calls: number, avgLatencyMs: number): string {
  return `Passed: ${okCalls} Of ${calls} | Avg Latency: ${avgLatencyMs} Ms`;
}

export default function App() {
  const [syncState, setSyncState] = useState<SyncState>("syncing");
  const [syncLatencyMs, setSyncLatencyMs] = useState<number | null>(null);
  const [showSubTasks, setShowSubTasks] = useState<boolean>(false);
  const [expandedTraces, setExpandedTraces] = useState<Record<number, boolean>>({});
  const [tools, setTools] = useState<ToolMeta[]>([]);
  const [taskInput, setTaskInput] = useState<string>(
    "Search research notes for image quality grading criteria and query SQLite for pending_review scans."
  );
  const [model, setModel] = useState<string>("qwen3:4b");
  const [mode, setMode] = useState<"baseline" | "recovery">("recovery");
  const [faultMode, setFaultMode] = useState<string>("none");
  const [running, setRunning] = useState<boolean>(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [lastCalls, setLastCalls] = useState<ToolCallTrace[]>([]);
  const [traces, setTraces] = useState<TraceEvent[]>([]);
  const [summary, setSummary] = useState<BenchmarkSummary | null>(null);

  const fetchAll = useCallback(async () => {
    const startedAt = performance.now();
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 8000);

    try {
      const [hRes, tRes, trRes, bRes] = await Promise.all([
        fetch(`${API_BASE}/health`, { signal: controller.signal }),
        fetch(`${API_BASE}/tools`, { signal: controller.signal }),
        fetch(`${API_BASE}/traces?limit=60`, { signal: controller.signal }),
        fetch(`${API_BASE}/benchmark/summary`, { signal: controller.signal }),
      ]);
      const elapsed = Math.round(performance.now() - startedAt);
      setSyncLatencyMs(elapsed);

      if (!hRes.ok) {
        setSyncState("unreachable");
        return;
      }

      setSyncState("connected");

      if (tRes.ok) {
        const tJson = await tRes.json();
        setTools(tJson.tools || []);
      }
      if (trRes.ok) {
        const trJson = await trRes.json();
        setTraces(trJson.traces || []);
      }
      if (bRes.ok) {
        const bJson = await bRes.json();
        setSummary(bJson);
      }
    } catch {
      setSyncState("unreachable");
      setSyncLatencyMs(null);
    } finally {
      window.clearTimeout(timeoutId);
    }
  }, []);

  const refreshAll = useCallback(async () => {
    setSyncState("syncing");
    await fetchAll();
  }, [fetchAll]);

  useEffect(() => {
    void fetchAll();
  }, [fetchAll]);

  async function handleSubmitTask(e: React.FormEvent) {
    e.preventDefault();
    if (!taskInput.trim() || running) return;

    const promptText = taskInput.trim();
    setMessages((prev) => [...prev, { role: "user", text: promptText }]);
    setRunning(true);

    const faultRule =
      faultMode !== "none"
        ? { action: "set", tool_name: "triage_retinal_image", mode: faultMode, fail_attempts: 1 }
        : { action: "clear" };

    try {
      const res = await fetch(`${API_BASE}/tasks/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          task: promptText,
          model,
          mode,
          task_id: "dashboard_run",
          fault_rule: faultRule,
        }),
      });
      const data = await res.json();
      setLastCalls(data.tool_calls || []);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `[${mode} · ${model} · steps=${data.steps_executed ?? 0}]\n${data.final_answer || "Completed."}`,
        },
      ]);
      await refreshAll();
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", text: `Request error: ${String(err)}` },
      ]);
    } finally {
      setRunning(false);
    }
  }

  function toggleTracePayload(idx: number) {
    setExpandedTraces((prev) => ({ ...prev, [idx]: !prev[idx] }));
  }

  const recoveryEvents = traces.filter(
    (ev) => !ev.ok || ev.attempt > 1 || ev.recovery_action !== "none" || ev.blocked_by_guardrail
  );
  const failedCount = recoveryEvents.filter((ev) => !ev.ok).length;
  const recoveredCount = recoveryEvents.filter((ev) => ev.ok && ev.attempt > 1).length;
  const guardrailCount = recoveryEvents.filter((ev) => ev.blocked_by_guardrail).length;

  const statusPillClass =
    syncState === "connected"
      ? "status-pill"
      : syncState === "syncing"
        ? "status-pill syncing"
        : "status-pill offline";

  const statusLabel =
    syncState === "connected"
      ? `Connected · ${syncLatencyMs ?? 0}ms`
      : syncState === "syncing"
        ? "Connecting / Syncing"
        : "Unreachable / Timed Out";

  return (
    <div className="app-shell">
      <header className="top-header">
        <div>
          <h1>Reliable MCP Agent &amp; Telemetry Console</h1>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="secondary subtask-toggle"
            aria-expanded={showSubTasks}
            onClick={() => setShowSubTasks((prev) => !prev)}
          >
            {showSubTasks ? "Hide Sub-Tasks" : "Show Sub-Tasks"}
          </button>
          <span className={statusPillClass} role="status" aria-live="polite">
            {statusLabel}
          </span>
          {syncState === "unreachable" && (
            <button type="button" className="secondary" onClick={refreshAll}>
              Retry
            </button>
          )}
        </div>
      </header>

      <div className="grid-2">
        <section className="card">
          <div className="card-header">
            <h2>Task Submission &amp; Agent Chat</h2>
          </div>
          <form onSubmit={handleSubmitTask}>
            <textarea
              rows={3}
              value={taskInput}
              onChange={(e) => setTaskInput(e.target.value)}
              placeholder="Submit a retinal triage, SQLite query, or notes search task..."
            />
            <div className="controls-row" style={{ marginTop: 10 }}>
              <select value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="qwen3:4b">qwen3:4b</option>
                <option value="llama3.1:8b">llama3.1:8b</option>
                <option value="llama3.2:3b">llama3.2:3b</option>
              </select>
              <select value={mode} onChange={(e) => setMode(e.target.value as "baseline" | "recovery")}>
                <option value="recovery">Mode: Recovery Enabled</option>
                <option value="baseline">Mode: Baseline (No Recovery)</option>
              </select>
              <select value={faultMode} onChange={(e) => setFaultMode(e.target.value)}>
                <option value="none">Fault: None</option>
                <option value="timeout">Inject: timeout (1x)</option>
                <option value="upstream_5xx">Inject: upstream_5xx (1x)</option>
                <option value="malformed_response">Inject: malformed_response (1x)</option>
              </select>
              <button type="submit" disabled={running}>
                {running ? "Running..." : "Run Task"}
              </button>
              <button
                type="button"
                className="secondary"
                onClick={refreshAll}
                disabled={syncState === "syncing"}
              >
                Refresh
              </button>
            </div>
          </form>

          <div className="chat-feed">
            {messages.length === 0 ? (
              <div className="msg assistant">
                Submit a prompt above to execute an agent run and inspect tool traces.
              </div>
            ) : (
              messages.map((m, idx) => (
                <div key={idx} className={`msg ${m.role}`}>
                  <strong>{m.role === "user" ? "You" : "Agent"}:</strong> {m.text}
                </div>
              ))
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <h2>Available MCP Tools &amp; Status</h2>
            <span className="mono">{tools.length} tools</span>
          </div>
          <div className="tool-list">
            {tools.map((t) => {
              const latest = lastCalls.find((c) => c.tool_name === t.name);
              const statusBadge = !latest
                ? { cls: "warn", label: "Idle" }
                : latest.ok
                  ? { cls: "ok", label: `OK · ${latest.latency_ms}ms` }
                  : { cls: "err", label: latest.error_code || "Error" };
              return (
                <div key={t.name} className="tool-item">
                  <div className="tool-header">
                    <span className="tool-title">{toTitleCaseWords(t.name)}</span>
                    <span className={`badge ${statusBadge.cls}`}>{statusBadge.label}</span>
                  </div>
                  {showSubTasks && (
                    <div className="tool-meta">
                      {t.access_tier === "write_gated"
                        ? "Access: Write Gated | Approval: Required"
                        : "Access: Read Only | Approval: Not Required"}
                      {latest?.attempts ? ` | Attempts: ${latest.attempts}` : ""}
                    </div>
                  )}
                  <div className="tool-pattern">{getStructuredToolSpec(t.name)}</div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-header">
          <h2>Execution Traces</h2>
          <span className="mono">{traces.length} events</span>
        </div>
        {traces.length === 0 ? (
          <p style={{ fontSize: "0.88rem", margin: 0 }}>No trace events logged yet.</p>
        ) : (
          <div className="trace-list">
            {traces.slice(0, 25).map((ev, idx) => {
              const isExpanded = Boolean(expandedTraces[idx]);
              return (
                <div key={idx}>
                  <div className="trace-row">
                    <span className="mono" style={{ fontVariantNumeric: "tabular-nums" }}>
                      {ev.timestamp.slice(11, 19)}
                    </span>
                    <span className={`badge ${ev.ok ? "ok" : "err"}`}>
                      {ev.ok ? "OK" : ev.error_code || "ERR"}
                    </span>
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {ev.tool_name}
                    </span>
                    <span style={{ fontSize: "0.84rem" }}>
                      {ev.recovery_action !== "none"
                        ? ev.recovery_action
                        : ev.repair_hint || ev.mode}
                      {showSubTasks
                        ? ` · step ${ev.step} · #${ev.attempt} · ${ev.run_id}`
                        : ""}
                    </span>
                    <span className="mono" style={{ fontVariantNumeric: "tabular-nums" }}>
                      {ev.latency_ms}ms
                    </span>
                    <button
                      type="button"
                      className="secondary subtask-toggle"
                      aria-expanded={isExpanded}
                      onClick={() => toggleTracePayload(idx)}
                    >
                      {isExpanded ? "Hide" : "Payload"}
                    </button>
                  </div>
                  {isExpanded && (
                    <div className="trace-payload mono">
                      <div>
                        <strong>args:</strong> {JSON.stringify(ev.arguments)}
                      </div>
                      {ev.repair_hint && (
                        <div>
                          <strong>repair_hint:</strong> {ev.repair_hint}
                        </div>
                      )}
                      {showSubTasks && (
                        <div>
                          <strong>meta:</strong> run={ev.run_id} mode={ev.mode} step={ev.step} attempt=
                          {ev.attempt}
                          {ev.failure_category ? ` category=${ev.failure_category}` : ""}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </section>

      <div className="grid-2 summary-grid">
        <section className="card">
          <div className="card-header">
            <h2>Failures, Retries &amp; Recovery</h2>
            <button
              type="button"
              className="secondary subtask-toggle"
              aria-expanded={showSubTasks}
              onClick={() => setShowSubTasks((prev) => !prev)}
            >
              {showSubTasks ? "Hide Sub-Tasks" : "Show Sub-Tasks"}
            </button>
          </div>
          <div className="kpi-row">
            <div className="kpi-box">
              <div className="kpi-label">Failures</div>
              <div className="kpi-val">{failedCount}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Recovered</div>
              <div className="kpi-val">{recoveredCount}</div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Guardrail Blocks</div>
              <div className="kpi-val">{guardrailCount}</div>
            </div>
          </div>

          {recoveryEvents.length === 0 ? (
            <p style={{ fontSize: "0.86rem", margin: 0 }}>
              No fault, retry, guardrail block, or repair events recorded yet.
            </p>
          ) : showSubTasks ? (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Tool</th>
                    <th>Attempt</th>
                    <th>Error / Guard</th>
                    <th>Recovery Action</th>
                  </tr>
                </thead>
                <tbody>
                  {recoveryEvents.slice(0, 15).map((ev, i) => (
                    <tr key={i}>
                      <td>{toTitleCaseWords(ev.tool_name)}</td>
                      <td className="mono">#{ev.attempt}</td>
                      <td>
                        <span className={`badge ${ev.blocked_by_guardrail ? "warn" : "err"}`}>
                          {toTitleCaseWords(ev.error_code || (ev.ok ? "Recovered" : "Error"))}
                        </span>
                      </td>
                      <td>{formatRecoveryActionText(ev.recovery_action)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p style={{ fontSize: "0.84rem", margin: 0 }}>
              {recoveryEvents.length} recovery event(s) logged. Toggle{" "}
              <strong>Show Sub-Tasks</strong> to inspect attempt breakdowns.
            </p>
          )}
        </section>

        <section className="card">
          <div className="card-header">
            <h2>Benchmark &amp; Mode Comparison</h2>
            {summary && <span className="mono">{summary.total_events} events</span>}
          </div>
          {summary ? (
            <>
              <div className="kpi-row">
                <div className="kpi-box">
                  <div className="kpi-label">Total Logged Events</div>
                  <div className="kpi-val">{summary.total_events}</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">SQLite Trace Rows</div>
                  <div className="kpi-val">{summary.sqlite_trace_rows}</div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Recovery Tool Success</div>
                  <div className="kpi-val">
                    {Math.round((summary.by_mode.recovery.tool_success_rate || 0) * 100)}%
                  </div>
                </div>
              </div>

              <div style={{ marginBottom: 12 }}>
                <div className="bar-row">
                  <span style={{ width: 130 }}>Recovery Mode</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.round((summary.by_mode.recovery.tool_success_rate || 0) * 100)}%`,
                      }}
                    />
                  </div>
                  <span className="mono">
                    {summary.by_mode.recovery.ok_calls}/{summary.by_mode.recovery.calls}
                  </span>
                </div>
                <div className="bar-row">
                  <span style={{ width: 130 }}>Baseline Mode</span>
                  <div className="bar-track">
                    <div
                      className="bar-fill muted"
                      style={{
                        width: `${Math.round((summary.by_mode.baseline.tool_success_rate || 0) * 100)}%`,
                      }}
                    />
                  </div>
                  <span className="mono">
                    {summary.by_mode.baseline.ok_calls}/{summary.by_mode.baseline.calls}
                  </span>
                </div>
              </div>

              <div>
                <div className="kpi-label" style={{ marginBottom: 6, fontWeight: 600 }}>
                  Per-Tool Calls
                </div>
                {summary.by_tool.map((t) => {
                  const pct = Math.round((t.ok_calls / Math.max(1, t.calls)) * 100);
                  return (
                    <div key={t.tool_name} className="bar-row">
                      <span style={{ width: 190 }}>{toTitleCaseWords(t.tool_name)}</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${pct}%` }} />
                      </div>
                      <span>{formatPerToolMetricText(t.ok_calls, t.calls, t.avg_latency_ms)}</span>
                    </div>
                  );
                })}
              </div>
            </>
          ) : (
            <p style={{ fontSize: "0.88rem", margin: 0 }}>Loading summary...</p>
          )}
        </section>
      </div>
    </div>
  );
}