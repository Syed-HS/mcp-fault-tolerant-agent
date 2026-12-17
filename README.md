Reliable MCP Agent & Telemetry Console

A fault-tolerant, tool-using AI agent built with a custom Model Context Protocol (MCP) server, FastAPI, React/Vite, and Ollama, deployed on Amazon EC2.

Overview

Custom MCP Tools:

triage_retinal_image & run_retinal_batch_eval — Retinal image triage and batch evaluation with bounded retries.

query_sqlite_readonly — Guarded read-only SQLite queries (SELECT / WITH ... SELECT).

upsert_triage_result & enqueue_review_item — Write-gated operations requiring explicit approval (approved=True).

search_research_notes — Hybrid search over local Markdown notes with source citations.

Fault Tolerance & Recovery: Deterministic fault injection (timeout, upstream_5xx, missing_file, malformed_response), structured error diagnostics (error_code, retryable, repair_hint), and automatic retry/repair loops.

Telemetry & Console: Real-time execution traces, tool status cards, and task runner UI backed by FastAPI.
Amazon EC2 Deployment

Self-Hosted Stateful Backend: The FastAPI API, MCP server, SQLite database (data/triage.db), Markdown notes corpus (data/notes/), and JSONL/SQLite telemetry logs are hosted on an Amazon EC2 Linux instance with persistent EBS storage.

Network & Process Hardening: Configured with restricted Security Group rules, reverse-proxy routing (Nginx/Caddy), and automatic process restart via systemd or Docker Compose.

Cost Management: Stop or terminate the EC2 instance in the AWS Console when idle to avoid ongoing compute charges.
UI Screenshots
![alt text](UI.png)![alt text](UI1.png)
Quick Start

# Start both FastAPI backend (:8000) and Vite frontend (:5173)
.\dev.ps1


Ensure Ollama is running locally on http://127.0.0.1:11434 with your tool-calling model (e.g., qwen3:4b).
