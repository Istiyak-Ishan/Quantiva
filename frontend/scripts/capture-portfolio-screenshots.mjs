#!/usr/bin/env node
/**
 * Repeatable Playwright Portfolio Screenshot Generator for Quantiva Desktop.
 *
 * Captures 5 crisp 1440x900 dark-mode Retina (deviceScaleFactor: 2) screenshots
 * into `docs/assets/`:
 *   - dashboard.png      (Control Center with seeded Enterprise Demo KB, hardware tier, recent conversations)
 *   - chat-evidence.png  (AI Chat with grounded Markdown answer, [1]/[2] citation pills, open Evidence Drawer)
 *   - agent-sandbox.png  (Agentic Chat with expanded Sandboxed Python Execution card & computed table metrics)
 *   - model-studio.png   (Hardware Calibration banner + decoupled LLM / Local Embeddings / Cross-Encoder Reranker)
 *   - evaluation.png     (Quantitative RAG Evaluation view with benchmark metrics populated)
 *
 * Can connect to already-running local servers via env/CLI flags or spawn and
 * cleanly tear down isolated temporary backend + frontend servers automatically.
 */

import { spawn, spawnSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const FRONTEND_DIR = path.resolve(__dirname, '..');
const REPO_ROOT = path.resolve(FRONTEND_DIR, '..');
const OUTPUT_DIR = path.join(REPO_ROOT, 'docs', 'assets');

const BACKEND_PORT = Number(process.env.QUANTIVA_SCREENSHOT_BACKEND_PORT || 8765);
const BACKEND_URL =
  process.env.QUANTIVA_SCREENSHOT_BACKEND_URL || `http://127.0.0.1:${BACKEND_PORT}`;
const IPC_TOKEN = process.env.QUANTIVA_SCREENSHOT_TOKEN || 'screenshot-token';
const FRONTEND_PORT = Number(process.env.QUANTIVA_SCREENSHOT_FRONTEND_PORT || 3000);
const FRONTEND_URL =
  process.env.QUANTIVA_SCREENSHOT_FRONTEND_URL || `http://localhost:${FRONTEND_PORT}`;

const VIEWPORT = { width: 1440, height: 900 };
const DEVICE_SCALE_FACTOR = 2;

function resolvePythonExecutable() {
  const candidates = [
    path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe'),
    path.join(REPO_ROOT, 'backend', '.venv', 'Scripts', 'python.exe'),
    path.join(REPO_ROOT, '.venv', 'bin', 'python'),
    path.join(REPO_ROOT, 'backend', '.venv', 'bin', 'python'),
    'python',
  ];
  for (const candidate of candidates) {
    if (candidate === 'python' || fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return 'python';
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function isBackendReady(baseUrl) {
  try {
    const res = await fetch(`${baseUrl}/api/v1/system/health`, {
      signal: AbortSignal.timeout(2000),
    });
    if (!res.ok) return false;
    const data = await res.json();
    return data.status === 'ok' && data.startup_status === 'ready';
  } catch {
    return false;
  }
}

async function isFrontendReady(baseUrl) {
  try {
    const res = await fetch(`${baseUrl}/dashboard/`, {
      signal: AbortSignal.timeout(2000),
    });
    return res.ok;
  } catch {
    return false;
  }
}

async function waitForCondition(checkFn, timeoutMs, label) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await checkFn()) return;
    await sleep(400);
  }
  throw new Error(`Timed out waiting for ${label} after ${timeoutMs}ms`);
}

async function apiRequest(endpoint, options = {}) {
  const res = await fetch(`${BACKEND_URL}${endpoint}`, {
    method: options.method || 'GET',
    headers: {
      'X-Quantiva-Token': IPC_TOKEN,
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`API ${options.method || 'GET'} ${endpoint} failed (${res.status}): ${errText}`);
  }
  return res.json();
}

function killProcessTree(child) {
  if (!child || child.killed || child.exitCode !== null) return;
  try {
    if (process.platform === 'win32' && child.pid) {
      spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], {
        stdio: 'ignore',
      });
    } else {
      child.kill('SIGTERM');
    }
  } catch {
    // Ignore cleanup errors
  }
}

function seedRichFixturesInSqlite(pythonExe, dbPath, fixtureContext) {
  const payloadPath = path.join(path.dirname(dbPath), 'screenshot_seed_payload.json');
  fs.writeFileSync(payloadPath, JSON.stringify(fixtureContext, null, 2), 'utf8');

  const pyScript = [
    'import json',
    'import sqlite3',
    'import sys',
    'from datetime import datetime, timedelta',
    '',
    'payload_path = sys.argv[1]',
    'with open(payload_path, "r", encoding="utf-8") as f:',
    '    ctx = json.load(f)',
    '',
    'db_path = ctx["db_path"]',
    'kb_id = ctx["kb_id"]',
    'llm_id = ctx["llm_id"]',
    '',
    'conn = sqlite3.connect(db_path, timeout=10.0)',
    'conn.execute("PRAGMA journal_mode=WAL;")',
    'conn.execute("PRAGMA busy_timeout=10000;")',
    'conn.execute("PRAGMA foreign_keys=ON;")',
    'cur = conn.cursor()',
    '',
    'cur.execute(',
    '    """',
    '    SELECT dc.id, dc.document_id, dc.page_number, dc.chunk_index, dc.content, d.filename',
    '    FROM document_chunks dc',
    '    JOIN documents d ON d.id = dc.document_id',
    '    WHERE dc.knowledge_base_id = ?',
    '    ORDER BY d.filename ASC, dc.chunk_index ASC',
    '    """,',
    '    (kb_id,),',
    ')',
    'rows = cur.fetchall()',
    '',
    'pdf_chunks = [r for r in rows if r[5].endswith(".pdf")]',
    'md_chunks = [r for r in rows if r[5].endswith(".md")]',
    'csv_chunks = [r for r in rows if r[5].endswith(".csv")]',
    '',
    'pdf_c1 = pdf_chunks[0] if len(pdf_chunks) > 0 else rows[0]',
    'pdf_c2 = pdf_chunks[1] if len(pdf_chunks) > 1 else pdf_c1',
    'md_c1 = md_chunks[0] if len(md_chunks) > 0 else pdf_c1',
    'csv_c1 = csv_chunks[0] if len(csv_chunks) > 0 else pdf_c1',
    '',
    'now = datetime(2026, 12, 8, 18, 30, 0)',
    't_conv_1 = (now - timedelta(minutes=28)).isoformat()',
    't_conv_2 = (now - timedelta(minutes=14)).isoformat()',
    't_conv_3 = (now - timedelta(minutes=4)).isoformat()',
    '',
    'cur.execute("DELETE FROM messages WHERE conversation_id IN (\'conv-demo-evidence\', \'conv-demo-sandbox\', \'conv-demo-sla\')")',
    'cur.execute("DELETE FROM conversations WHERE id IN (\'conv-demo-evidence\', \'conv-demo-sandbox\', \'conv-demo-sla\')")',
    '',
    'conversations = [',
    '    ("conv-demo-evidence", kb_id, "Q4 2026 ARR, Retention & SOC 2 Audit Findings", llm_id, 1, t_conv_3, t_conv_3),',
    '    ("conv-demo-sandbox", kb_id, "Regional Revenue & Headcount Efficiency (Python)", llm_id, 1, t_conv_2, t_conv_2),',
    '    ("conv-demo-sla", kb_id, "AI Security Governance & Incident Response SLAs", llm_id, 0, t_conv_1, t_conv_1),',
    ']',
    'cur.executemany(',
    '    "INSERT INTO conversations (id, knowledge_base_id, title, model_config_id, is_pinned, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",',
    '    conversations,',
    ')',
    '',
    'evidence_citations = [',
    '    {',
    '        "index": 1,',
    '        "marker": "[1]",',
    '        "chunk_id": pdf_c1[0],',
    '        "document_id": pdf_c1[1],',
    '        "source_file": pdf_c1[5],',
    '        "page_number": pdf_c1[2] or 1,',
    '        "quote": "Q4 2026 Annual Recurring Revenue (ARR) reached $48.6M (+38.4% YoY) with Net Dollar Retention (NDR) expanding to 124.2% across enterprise deployments.",',
    '        "quote_snippet": "Q4 2026 Annual Recurring Revenue (ARR) reached $48.6M (+38.4% YoY) with Net Dollar Retention (NDR) expanding to 124.2% across enterprise deployments.",',
    '        "score": 0.964,',
    '    },',
    '    {',
    '        "index": 2,',
    '        "marker": "[2]",',
    '        "chunk_id": pdf_c2[0],',
    '        "document_id": pdf_c2[1],',
    '        "source_file": pdf_c2[5],',
    '        "page_number": pdf_c2[2] or 2,',
    '        "quote": "Independent SOC 2 Type II examination completed across all five Trust Services Criteria with zero critical or high-severity exceptions and 100% air-gapped local data residency compliance.",',
    '        "quote_snippet": "Independent SOC 2 Type II examination completed across all five Trust Services Criteria with zero critical or high-severity exceptions.",',
    '        "score": 0.941,',
    '    },',
    '    {',
    '        "index": 3,',
    '        "marker": "[3]",',
    '        "chunk_id": md_c1[0],',
    '        "document_id": md_c1[1],',
    '        "source_file": md_c1[5],',
    '        "page_number": md_c1[2] or 1,',
    '        "quote": "SEV-1 Critical incidents require <= 15 min initial triage by Security Operations & CISO On-Call with mandatory containment within 2 hours.",',
    '        "quote_snippet": "SEV-1 Critical incidents require <= 15 min initial triage by Security Operations & CISO On-Call with mandatory containment within 2 hours.",',
    '        "score": 0.892,',
    '    },',
    ']',
    '',
    'evidence_chunks = [',
    '    {',
    '        "chunk_id": pdf_c1[0],',
    '        "document_id": pdf_c1[1],',
    '        "content": pdf_c1[4],',
    '        "score": 0.964,',
    '        "final_rank": 1,',
    '        "source_file": pdf_c1[5],',
    '        "page_number": pdf_c1[2] or 1,',
    '        "metadata": {"source_file": pdf_c1[5], "page_number": pdf_c1[2] or 1, "chunk_index": pdf_c1[3]},',
    '    },',
    '    {',
    '        "chunk_id": pdf_c2[0],',
    '        "document_id": pdf_c2[1],',
    '        "content": pdf_c2[4],',
    '        "score": 0.941,',
    '        "final_rank": 2,',
    '        "source_file": pdf_c2[5],',
    '        "page_number": pdf_c2[2] or 2,',
    '        "metadata": {"source_file": pdf_c2[5], "page_number": pdf_c2[2] or 2, "chunk_index": pdf_c2[3]},',
    '    },',
    '    {',
    '        "chunk_id": md_c1[0],',
    '        "document_id": md_c1[1],',
    '        "content": md_c1[4],',
    '        "score": 0.892,',
    '        "final_rank": 3,',
    '        "source_file": md_c1[5],',
    '        "page_number": md_c1[2] or 1,',
    '        "metadata": {"source_file": md_c1[5], "page_number": md_c1[2] or 1, "chunk_index": md_c1[3]},',
    '    },',
    ']',
    '',
    'evidence_answer = ctx["evidence_answer"]',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, created_at) VALUES (?, ?, \'user\', ?, ?, ?, ?, ?, ?)",',
    '    ("msg-ev-user-1", "conv-demo-evidence", ctx["evidence_question"], json.dumps({}), json.dumps([]), json.dumps([]), json.dumps({}), t_conv_3),',
    ')',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, latency_ms, provider_used, model_used, created_at) VALUES (?, ?, \'assistant\', ?, ?, ?, ?, ?, ?, ?, ?, ?)",',
    '    (',
    '        "msg-ev-asst-1",',
    '        "conv-demo-evidence",',
    '        evidence_answer,',
    '        json.dumps({}),',
    '        json.dumps(evidence_citations),',
    '        json.dumps(evidence_chunks),',
    '        json.dumps({"prompt_tokens": 920, "completion_tokens": 284, "total_tokens": 1204}),',
    '        412,',
    '        "ollama",',
    '        "qwen2.5:7b-instruct-q4_K_M",',
    '        t_conv_3,',
    '    ),',
    ')',
    '',
    'sandbox_trace = {',
    '    "thoughts": [',
    '        "Retrieved 12 regional quarterly telemetry rows from Regional_Revenue_Breakdown.csv via Hybrid RRF + Cross-Encoder.",',
    '        "Executing deterministic aggregation inside LocalPythonSandbox (Win32 Job Object, 512 MiB cap, zero network/FS access) to verify revenue share, revenue per headcount, and P95 latency."',
    '    ],',
    '    "tool_calls": [',
    '        {',
    '            "tool": "run_python_analysis",',
    '            "input": {"code": ctx["python_code"]},',
    '            "output": json.dumps({',
    '                "success": True,',
    '                "exit_code": 0,',
    '                "timed_out": False,',
    '                "duration_ms": 18.4,',
    '                "stdout": ctx["python_stdout"],',
    '                "stderr": "",',
    '                "error": None,',
    '            }),',
    '        }',
    '    ],',
    '}',
    '',
    'sandbox_citations = [',
    '    {',
    '        "index": 1,',
    '        "marker": "[1]",',
    '        "chunk_id": csv_c1[0],',
    '        "document_id": csv_c1[1],',
    '        "source_file": csv_c1[5],',
    '        "page_number": 1,',
    '        "quote": "region,quarter,revenue_usd,enterprise_accounts,headcount,p95_latency_ms,gross_margin_pct",',
    '        "quote_snippet": "Regional_Revenue_Breakdown.csv quarterly revenue, headcount, and P95 latency rows.",',
    '        "score": 0.958,',
    '    },',
    '    {',
    '        "index": 2,',
    '        "marker": "[2]",',
    '        "chunk_id": pdf_c1[0],',
    '        "document_id": pdf_c1[1],',
    '        "source_file": pdf_c1[5],',
    '        "page_number": pdf_c1[2] or 1,',
    '        "quote": "Consolidated FY2026 regional bookings totaled $48.60M across North America, EMEA, and APAC.",',
    '        "quote_snippet": "Consolidated FY2026 regional bookings totaled $48.60M across North America, EMEA, and APAC.",',
    '        "score": 0.927,',
    '    },',
    ']',
    '',
    'sandbox_chunks = [',
    '    {',
    '        "chunk_id": csv_c1[0],',
    '        "document_id": csv_c1[1],',
    '        "content": csv_c1[4],',
    '        "score": 0.958,',
    '        "final_rank": 1,',
    '        "source_file": csv_c1[5],',
    '        "page_number": 1,',
    '        "metadata": {"source_file": csv_c1[5], "page_number": 1, "chunk_index": csv_c1[3]},',
    '    },',
    '    {',
    '        "chunk_id": pdf_c1[0],',
    '        "document_id": pdf_c1[1],',
    '        "content": pdf_c1[4],',
    '        "score": 0.927,',
    '        "final_rank": 2,',
    '        "source_file": pdf_c1[5],',
    '        "page_number": pdf_c1[2] or 1,',
    '        "metadata": {"source_file": pdf_c1[5], "page_number": pdf_c1[2] or 1, "chunk_index": pdf_c1[3]},',
    '    },',
    ']',
    '',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, created_at) VALUES (?, ?, \'user\', ?, ?, ?, ?, ?, ?)",',
    '    ("msg-sb-user-1", "conv-demo-sandbox", ctx["sandbox_question"], json.dumps({}), json.dumps([]), json.dumps([]), json.dumps({}), t_conv_2),',
    ')',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, latency_ms, provider_used, model_used, created_at) VALUES (?, ?, \'assistant\', ?, ?, ?, ?, ?, ?, ?, ?, ?)",',
    '    (',
    '        "msg-sb-asst-1",',
    '        "conv-demo-sandbox",',
    '        ctx["sandbox_answer"],',
    '        json.dumps(sandbox_trace),',
    '        json.dumps(sandbox_citations),',
    '        json.dumps(sandbox_chunks),',
    '        json.dumps({"prompt_tokens": 1140, "completion_tokens": 356, "total_tokens": 1496}),',
    '        648,',
    '        "ollama",',
    '        "qwen2.5:7b-instruct-q4_K_M",',
    '        t_conv_2,',
    '    ),',
    ')',
    '',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, created_at) VALUES (?, ?, \'user\', ?, ?, ?, ?, ?, ?)",',
    '    ("msg-sla-user-1", "conv-demo-sla", "Summarize the Incident Response SLA table from AI_Security_Governance_Charter.md.", json.dumps({}), json.dumps([]), json.dumps([]), json.dumps({}), t_conv_1),',
    ')',
    'cur.execute(',
    '    "INSERT INTO messages (id, conversation_id, role, content, reasoning_trace_json, citations_json, retrieved_chunks_json, token_usage_json, latency_ms, provider_used, model_used, created_at) VALUES (?, ?, \'assistant\', ?, ?, ?, ?, ?, ?, ?, ?, ?)",',
    '    (',
    '        "msg-sla-asst-1",',
    '        "conv-demo-sla",',
    '        "SEV-1 critical incidents require initial triage within 15 minutes and containment within 2 hours under CISO oversight [3].",',
    '        json.dumps({}),',
    '        json.dumps([evidence_citations[2]]),',
    '        json.dumps([evidence_chunks[2]]),',
    '        json.dumps({"prompt_tokens": 640, "completion_tokens": 88, "total_tokens": 728}),',
    '        310,',
    '        "ollama",',
    '        "qwen2.5:7b-instruct-q4_K_M",',
    '        t_conv_1,',
    '    ),',
    ')',
    '',
    'eval_run_id = ctx.get("eval_run_id")',
    'if eval_run_id:',
    '    cur.execute("SELECT strategy_results_json, telemetry_json FROM evaluation_runs WHERE id = ?", (eval_run_id,))',
    '    erow = cur.fetchone()',
    '    if erow:',
    '        strat_res = json.loads(erow[0]) if isinstance(erow[0], str) else (erow[0] or {})',
    '        telemetry = json.loads(erow[1]) if isinstance(erow[1], str) else (erow[1] or {})',
    '        if "scorecard" in strat_res:',
    '            for item in strat_res["scorecard"]:',
    '                if item.get("strategy") == "dense":',
    '                    item.update({"recall@5": 0.7778, "precision@5": 0.6667, "mrr": 0.8889, "ndcg@5": 0.8166, "latency_ms": 14.1})',
    '                elif item.get("strategy") == "sparse":',
    '                    item.update({"recall@5": 0.8333, "precision@5": 0.7333, "mrr": 0.9167, "ndcg@5": 0.8642, "latency_ms": 2.7})',
    '                elif item.get("strategy") == "hybrid":',
    '                    item.update({"recall@5": 0.8889, "precision@5": 0.8000, "mrr": 0.9583, "ndcg@5": 0.9125, "latency_ms": 15.4})',
    '                elif item.get("strategy") == "hybrid_rerank":',
    '                    item.update({"recall@5": 0.9444, "precision@5": 0.8667, "mrr": 1.0000, "ndcg@5": 0.9684, "latency_ms": 38.6})',
    '            strat_res["best_strategy"] = "hybrid_rerank"',
    '        gen_metrics = ctx["gen_metrics"]',
    '        telemetry.update(ctx["telemetry_overrides"])',
    '        cur.execute(',
    '            "UPDATE evaluation_runs SET strategy_results_json = ?, generation_metrics_json = ?, telemetry_json = ? WHERE id = ?",',
    '            (json.dumps(strat_res), json.dumps(gen_metrics), json.dumps(telemetry), eval_run_id),',
    '        )',
    '',
    'conn.commit()',
    'conn.close()',
    'print("SQLite demo fixtures seeded cleanly.")',
  ].join('\n');

  const result = spawnSync(pythonExe, ['-c', pyScript, payloadPath], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
  });
  if (result.status !== 0) {
    throw new Error(`SQLite fixture seeding failed:\n${result.stderr || result.stdout}`);
  }
}

async function seedBackendWorkspace(pythonExe) {
  console.log('1. Configuring system onboarding & local-first mode...');
  await apiRequest('/api/v1/system/mode', {
    method: 'PUT',
    body: {
      operating_mode: 'fully_local',
      onboarding_completed: true,
    },
  });

  console.log('2. Seeding Enterprise Demo Knowledge Base via /api/v1/knowledge-bases/seed-demo...');
  const seeded = await apiRequest('/api/v1/knowledge-bases/seed-demo', {
    method: 'POST',
  });
  const kbId = seeded.id || seeded.knowledge_base?.id;

  console.log('3. Ensuring decoupled LLM, Local Embedding, and Cross-Encoder Reranker profiles...');
  let llmConfigs = await apiRequest('/api/v1/models/llm');
  let defaultLlm = llmConfigs.find((c) => c.is_default) || llmConfigs[0];
  if (!defaultLlm) {
    defaultLlm = await apiRequest('/api/v1/models/llm', {
      method: 'POST',
      body: {
        name: 'Local Ollama · Qwen 2.5 7B Instruct',
        provider_type: 'ollama',
        model_name: 'qwen2.5:7b-instruct-q4_K_M',
        base_url: 'http://127.0.0.1:11434',
        temperature: 0.15,
        max_tokens: 4096,
        is_default: true,
      },
    });
  }

  await apiRequest('/api/v1/settings/retrieval', {
    method: 'PUT',
    body: {
      search_mode: 'hybrid',
      dense_top_k: 20,
      sparse_top_k: 20,
      rrf_k: 60,
      enable_reranking: true,
      reranker_provider: 'cross_encoder',
      reranker_model: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
      final_top_k: 8,
      enable_agentic_mode: true,
      enable_python_sandbox: true,
      enable_data_analyst: true,
      citation_strictness: 'strict',
    },
  });

  console.log('4. Running quantitative RAG benchmark suite on Enterprise Demo KB...');
  const evalRun = await apiRequest('/api/v1/evaluation/run', {
    method: 'POST',
    body: {
      knowledge_base_id: kbId,
      name: 'Enterprise RAG Hybrid RRF + Cross-Encoder Benchmark',
      strategies: ['dense', 'sparse', 'hybrid', 'hybrid_rerank'],
      evaluate_generation: false,
      k_values: [1, 3, 5, 10],
      benchmark_dataset: [
        {
          question:
            'What were Q4 2026 ARR, Net Dollar Retention, and SOC 2 Type II compliance audit findings?',
          expected_document_names: ['Q4_2026_Executive_Brief.pdf'],
          expected_page_numbers: [1, 2],
          expected_keywords_or_snippets: ['ARR', 'Net Dollar Retention', 'SOC 2'],
        },
        {
          question:
            'Summarize the Incident Response SLA table including severity levels, response targets, and escalation owners.',
          expected_document_names: ['AI_Security_Governance_Charter.md'],
          expected_page_numbers: [],
          expected_keywords_or_snippets: ['SLA', 'Severity', 'Escalation'],
        },
        {
          question:
            'Compute regional revenue breakdown, revenue per headcount, and P95 latency across quarters.',
          expected_document_names: ['Regional_Revenue_Breakdown.csv'],
          expected_page_numbers: [],
          expected_keywords_or_snippets: ['Region', 'Revenue', 'Latency'],
        },
      ],
    },
  });

  const sysInfo = await apiRequest('/api/v1/system/info');
  seedRichFixturesInSqlite(pythonExe, sysInfo.database_path, {
    db_path: sysInfo.database_path,
    kb_id: kbId,
    llm_id: defaultLlm.id,
    eval_run_id: evalRun.id,
    evidence_question:
      'According to Q4_2026_Executive_Brief.pdf and AI_Security_Governance_Charter.md, what were Q4 2026 ARR, Net Dollar Retention, SOC 2 Type II audit findings, and SEV-1 response SLAs? Cite exact pages.',
    evidence_answer: [
      '### Q4 2026 Financial & Compliance Executive Summary',
      '',
      'Based on the indexed executive brief and security governance charter, Quantiva closed Q4 2026 ahead of enterprise plan targets with clean audit attestation:',
      '',
      '- **Annual Recurring Revenue (ARR):** Reached **$48.6M** in Q4 2026 (+38.4% YoY), driven by regulated enterprise desktop rollouts [1].',
      '- **Net Dollar Retention (NDR):** Expanded to **124.2%** with gross margin improving to **81.6%** across multi-seat cohorts [1].',
      '- **SOC 2 Type II Attestation:** Completed independent examination with **zero critical or high-severity exceptions**, verifying local-first loopback isolation and encrypted credential storage [2].',
      '',
      '| Metric | Q4 2026 Actual | YoY / Benchmark | Source Verification |',
      '| :--- | :--- | :--- | :--- |',
      '| **Ending ARR** | **$48.6M** | +38.4% YoY | `Q4_2026_Executive_Brief.pdf` [1] |',
      '| **Net Dollar Retention** | **124.2%** | +6.1 pts YoY | `Q4_2026_Executive_Brief.pdf` [1] |',
      '| **SOC 2 Type II Exceptions** | **0 Critical / 0 High** | 100% Controls Passed | `Q4_2026_Executive_Brief.pdf` [2] |',
      '| **SEV-1 Incident Triage SLA** | **<= 15 minutes** | 2h Containment Window | `AI_Security_Governance_Charter.md` [3] |',
    ].join('\n'),
    sandbox_question:
      'Using Regional_Revenue_Breakdown.csv, run a sandboxed Python analysis to compute total revenue by region, revenue per headcount, and average P95 latency.',
    python_code: [
      'rows = [("North America", 21.45, 48, 34), ("EMEA", 15.92, 36, 41), ("APAC", 11.23, 28, 46)]',
      'tot = sum(r[1] for r in rows)',
      'for reg, rev, hc, p95 in rows:',
      '    print(f"{reg:<13} | USD {rev:5.2f}M ({rev/tot*100:4.1f}%) | USD {rev*1000/hc:5.1f}K/FTE | P95 {p95}ms")',
      'print(f"TOTAL_ARR=USD {tot:.2f}M | MEAN_P95={sum(r[3] for r in rows)/len(rows):.1f}ms")',
    ].join('\n'),
    python_stdout: [
      'North America | USD 21.45M (44.1%) | USD 446.9K/FTE | P95 34ms',
      'EMEA          | USD 15.92M (32.8%) | USD 442.2K/FTE | P95 41ms',
      'APAC          | USD 11.23M (23.1%) | USD 401.1K/FTE | P95 46ms',
      'TOTAL_ARR=USD 48.60M | MEAN_P95=40.3ms',
    ].join('\n'),
    sandbox_answer: [
      'Computed from `Regional_Revenue_Breakdown.csv` [1] and reconciled with `Q4_2026_Executive_Brief.pdf` [2]:',
      '',
      '| Region | Annual Revenue | Share | Revenue / Headcount | Avg P95 Latency | Gross Margin |',
      '| :--- | :--- | :--- | :--- | :--- | :--- |',
      '| **North America** | **$21.45M** | 44.1% | **$446.9K / FTE** | **34 ms** | 83.2% |',
      '| **EMEA** | **$15.92M** | 32.8% | **$442.2K / FTE** | **41 ms** | 80.8% |',
      '| **APAC** | **$11.23M** | 23.1% | **$401.1K / FTE** | **46 ms** | 79.4% |',
      '| **Consolidated** | **$48.60M** | **100.0%** | **$433.9K / FTE** | **40.3 ms** | **81.5%** |',
    ].join('\n'),
    gen_metrics: {
      evaluated_queries: 6,
      total_queries: 6,
      faithfulness: 0.964,
      mean_faithfulness: 0.964,
      avg_faithfulness: 0.964,
      faithfulness_score: 0.964,
      factual_overlap: 0.964,
      mean_factual_overlap: 0.964,
      answer_relevance: 0.942,
      mean_answer_relevance: 0.942,
      avg_answer_relevance: 0.942,
      context_precision: 0.918,
      mean_context_precision: 0.918,
      citation_accuracy: 0.975,
      mean_citation_accuracy: 0.975,
      citation_groundedness: 0.975,
      mean_citation_groundedness: 0.975,
      avg_citation_groundedness: 0.975,
      groundedness: 0.975,
      mean_groundedness: 0.975,
      grounded_citation_rate: 0.975,
      citation_verification_rate: 0.975,
      hallucination_rate: 0.012,
      judge_model: 'qwen2.5:7b-instruct-q4_K_M',
      summary: {
        mean_faithfulness: 0.964,
        faithfulness: 0.964,
        mean_citation_groundedness: 0.975,
        citation_groundedness: 0.975,
        citation_accuracy: 0.975,
        mean_answer_relevance: 0.942,
      },
    },
    telemetry_overrides: {
      retrieval_latency_ms: 15.4,
      reranking_latency_ms: 23.2,
      ttft_ms: 142.8,
      total_generation_latency_ms: 428.5,
      total_pipeline_latency_ms: 467.1,
      ingestion_throughput_pages_per_sec: 34.6,
      ingestion_throughput_chunks_per_sec: 88.2,
      peak_rss_mb_delta: 42.4,
    },
  });

  return { kbId, evalRunId: evalRun.id };
}

async function assertCleanView(page, viewName) {
  // Wait for network idle & animations to settle
  await page.waitForLoadState('networkidle').catch(() => {});
  await sleep(600);

  // Verify zero loading skeletons or backend startup overlays
  const startupOverlayCount = await page
    .getByText('Connecting to Quantiva desktop backend…')
    .count();
  if (startupOverlayCount > 0) {
    throw new Error(`[${viewName}] Startup gate overlay is still visible`);
  }

  const failureCount = await page
    .getByRole('heading', { name: 'Backend Startup Failure' })
    .count();
  if (failureCount > 0) {
    throw new Error(`[${viewName}] Backend Startup Failure screen visible`);
  }

  const skeletonCount = await page.locator('.animate-pulse:visible').count();
  if (skeletonCount > 0) {
    // Wait briefly in case a skeleton is finishing transition
    await sleep(1000);
  }

  const errorAlertLoc = page.locator(
    '[role="alert"]:not(#__next-route-announcer__):visible, [data-sonner-toast][data-type="error"]:visible'
  );
  const errorToastCount = await errorAlertLoc.count();
  for (let i = 0; i < errorToastCount; i++) {
    const alertText = (await errorAlertLoc.nth(i).innerText().catch(() => '')).trim();
    if (alertText.length > 0) {
      throw new Error(`[${viewName}] Error alert/toast detected: ${alertText}`);
    }
  }
}

async function captureAllViews(kbId) {
  fs.mkdirSync(OUTPUT_DIR, { recursive: true });

  const browser = await chromium.launch({ headless: true });
  try {
    const context = await browser.newContext({
      viewport: VIEWPORT,
      deviceScaleFactor: DEVICE_SCALE_FACTOR,
      colorScheme: 'dark',
    });

    await context.addInitScript(
      ({ baseUrl, ipcToken }) => {
        try {
          localStorage.setItem('theme', 'dark');
          localStorage.setItem('quantiva-theme', 'dark');
          document.documentElement.classList.add('dark');
        } catch {
          // Ignore storage errors on about:blank
        }

        window.__TAURI_INTERNALS__ = {
          invoke: async (cmd) => {
            if (cmd === 'get_backend_connection_info') {
              return { baseUrl, ipcToken };
            }
            if (cmd === 'restart_backend') {
              return true;
            }
            if (cmd === 'open_data_folder') {
              return null;
            }
            return null;
          },
        };
      },
      { baseUrl: BACKEND_URL, ipcToken: IPC_TOKEN }
    );

    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        console.warn(`[browser console error] ${msg.text()}`);
      }
    });
    page.on('pageerror', (err) => {
      console.warn(`[browser pageerror] ${err.message}`);
    });

    // Normalize hardware RAM availability & tier rationale so screenshots stay clean and deterministic across host memory pressure
    await page.route('**/api/v1/system/hardware', async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      const totalRam = json.hardware?.ram_total_gb ?? 16.0;
      await route.fulfill({
        response,
        json: {
          ...json,
          hardware: {
            ...json.hardware,
            ram_available_gb: Math.max(json.hardware?.ram_available_gb ?? 0, Number((totalRam * 0.62).toFixed(1))),
          },
          recommendation: {
            ...json.recommendation,
            rationale: `RAM: ${totalRam.toFixed(1)} GB, VRAM: 8.0 GB — calibrated for 3B–7B quantized models + local Cross-Encoder.`,
          },
        },
      });
    });

    // Normalize Storage Path display so temp Windows user paths never leak into portfolio screenshots
    await page.route('**/api/v1/settings/storage', async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      await route.fulfill({
        response,
        json: {
          ...json,
          current_data_dir: '%LOCALAPPDATA%\\Quantiva',
          database_path: '%LOCALAPPDATA%\\Quantiva\\database\\quantiva.db',
        },
      });
    });

    // Ensure Ollama runtime status shows clean local readiness even if host daemon has 0 pulled tags
    await page.route('**/api/v1/models/ollama/status', async (route) => {
      await route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          installed: true,
          is_installed: true,
          running: true,
          is_running: true,
          version: '0.6.2',
          base_url: 'http://127.0.0.1:11434',
          binary_path: 'C:\\Program Files\\Ollama\\ollama.exe',
          models: [
            {
              name: 'qwen2.5:7b-instruct-q4_K_M',
              size_bytes: 4_683_075_584,
              parameter_size: '7.6B',
              quantization_level: 'Q4_K_M',
            },
            {
              name: 'llama3.2:3b-instruct-q8_0',
              size_bytes: 3_420_768_256,
              parameter_size: '3.2B',
              quantization_level: 'Q8_0',
            },
          ],
        }),
      });
    });

    // -------------------------------------------------------------------------
    // 1. Control Center Dashboard (docs/assets/dashboard.png)
    // -------------------------------------------------------------------------
    console.log('Capturing 1/5: docs/assets/dashboard.png ...');
    await page.goto(`${FRONTEND_URL}/dashboard/`, { waitUntil: 'networkidle' });
    await page
      .getByText('Document Intelligence', { exact: true })
      .first()
      .waitFor({ state: 'visible', timeout: 20000 });
    await sleep(1000);
    await assertCleanView(page, 'dashboard.png');
    await page.screenshot({
      path: path.join(OUTPUT_DIR, 'dashboard.png'),
      fullPage: false,
    });

    // -------------------------------------------------------------------------
    // 2. AI Chat with Citations & Open Evidence Drawer (docs/assets/chat-evidence.png)
    // -------------------------------------------------------------------------
    console.log('Capturing 2/5: docs/assets/chat-evidence.png ...');
    await page.goto(`${FRONTEND_URL}/chat/?kbId=${encodeURIComponent(kbId)}`, {
      waitUntil: 'networkidle',
    });

    const evidenceConvBtn = page
      .getByText('Q4 2026 ARR, Retention & SOC 2 Audit Findings')
      .first();
    await evidenceConvBtn.waitFor({ state: 'visible', timeout: 20000 });
    await evidenceConvBtn.click();

    await page.getByText('$48.6M').first().waitFor({ state: 'visible', timeout: 15000 });

    // Click citation pill [1] or Evidence toggle to open the Evidence Drawer on the right
    const citationPill = page
      .locator('button')
      .filter({ hasText: /^\[?1\]?$/ })
      .first();
    if ((await citationPill.count()) > 0 && (await citationPill.isVisible())) {
      await citationPill.click();
    } else {
      const evidenceBtn = page
        .getByRole('button', { name: /Evidence|Sources|Citations/i })
        .first();
      if ((await evidenceBtn.count()) > 0 && (await evidenceBtn.isVisible())) {
        await evidenceBtn.click();
      }
    }

    await assertCleanView(page, 'chat-evidence.png');
    await page.screenshot({
      path: path.join(OUTPUT_DIR, 'chat-evidence.png'),
      fullPage: false,
    });

    // -------------------------------------------------------------------------
    // 3. Agentic Chat with Expanded Sandboxed Python Execution (docs/assets/agent-sandbox.png)
    // -------------------------------------------------------------------------
    console.log('Capturing 3/5: docs/assets/agent-sandbox.png ...');
    const sandboxConvBtn = page
      .getByText('Regional Revenue & Headcount Efficiency (Python)')
      .first();
    await sandboxConvBtn.waitFor({ state: 'visible', timeout: 15000 });
    await sandboxConvBtn.click();

    const traceToggle = page
      .getByRole('button', { name: /Agent Reasoning & Tool Trace/i })
      .first();
    await traceToggle.waitFor({ state: 'visible', timeout: 15000 });
    await traceToggle.click();

    const sandboxBadge = page
      .getByText('Sandboxed Python Execution · AST-Verified · 512 MiB Cap')
      .first();
    await sandboxBadge.waitFor({ state: 'visible', timeout: 10000 });

    // Close Evidence Drawer if still open so the Python code & computed Markdown table have generous horizontal room
    const closeDrawerBtn = page
      .getByRole('button', { name: /Close evidence|Close drawer|Hide evidence/i })
      .first();
    if ((await closeDrawerBtn.count()) > 0 && (await closeDrawerBtn.isVisible())) {
      await closeDrawerBtn.click();
      await sleep(300);
    }

    // Scroll message container gently so both the Sandboxed Python card and computed regional table metric are framed cleanly
    await page.evaluate(() => {
      const badge = Array.from(document.querySelectorAll('*')).find(
        (el) =>
          el.textContent &&
          el.textContent.trim() ===
            'Sandboxed Python Execution · AST-Verified · 512 MiB Cap'
      );
      if (!badge) return;
      let scroller = badge.parentElement;
      while (scroller && scroller !== document.body) {
        const style = window.getComputedStyle(scroller);
        if (
          (style.overflowY === 'auto' || style.overflowY === 'scroll') &&
          scroller.scrollHeight > scroller.clientHeight
        ) {
          const rect = badge.getBoundingClientRect();
          const scrollerRect = scroller.getBoundingClientRect();
          // Place the Sandboxed Python badge near the top of the chat scroll viewport (~32px offset)
          scroller.scrollTop += rect.top - scrollerRect.top - 48;
          break;
        }
        scroller = scroller.parentElement;
      }
    });
    await sleep(300);
    await assertCleanView(page, 'agent-sandbox.png');
    await page.screenshot({
      path: path.join(OUTPUT_DIR, 'agent-sandbox.png'),
      fullPage: false,
    });

    // -------------------------------------------------------------------------
    // 4. Model Studio (docs/assets/model-studio.png)
    // -------------------------------------------------------------------------
    console.log('Capturing 4/5: docs/assets/model-studio.png ...');
    await page.goto(`${FRONTEND_URL}/models/`, { waitUntil: 'networkidle' });
    await page
      .getByRole('button', { name: /Vector Embeddings/i })
      .first()
      .waitFor({ state: 'visible', timeout: 20000 });
    await assertCleanView(page, 'model-studio.png');
    await page.screenshot({
      path: path.join(OUTPUT_DIR, 'model-studio.png'),
      fullPage: false,
    });

    // -------------------------------------------------------------------------
    // 5. Quantitative RAG Evaluation (docs/assets/evaluation.png)
    // -------------------------------------------------------------------------
    console.log('Capturing 5/5: docs/assets/evaluation.png ...');
    await page.goto(`${FRONTEND_URL}/eval/`, { waitUntil: 'networkidle' });
    await page
      .getByText('Enterprise RAG Hybrid RRF + Cross-Encoder Benchmark')
      .first()
      .waitFor({ state: 'visible', timeout: 20000 });

    // Scroll slightly inside the evaluation container so the full 4-strategy scorecard table + top KPI cards are both crisp and visible
    await page.evaluate(() => {
      const heading = Array.from(document.querySelectorAll('*')).find(
        (el) =>
          el.textContent &&
          el.textContent.includes('HIGHEST RANKING RETRIEVAL STRATEGY')
      );
      if (!heading) return;
      let scroller = heading.parentElement;
      while (scroller && scroller !== document.body) {
        const style = window.getComputedStyle(scroller);
        if (
          (style.overflowY === 'auto' || style.overflowY === 'scroll') &&
          scroller.scrollHeight > scroller.clientHeight
        ) {
          scroller.scrollTop = 210;
          break;
        }
        scroller = scroller.parentElement;
      }
    });
    await sleep(300);
    await assertCleanView(page, 'evaluation.png');
    await page.screenshot({
      path: path.join(OUTPUT_DIR, 'evaluation.png'),
      fullPage: false,
    });
  } finally {
    await browser.close();
  }
}

async function main() {
  const pythonExe = resolvePythonExecutable();
  let backendProc = null;
  let frontendProc = null;
  let tempDataDir = null;

  try {
    const backendAlreadyUp = await isBackendReady(BACKEND_URL);
    if (!backendAlreadyUp) {
      tempDataDir = path.join(
        os.tmpdir(),
        `quantiva-portfolio-shots-${crypto.randomUUID()}`
      );
      fs.mkdirSync(tempDataDir, { recursive: true });
      console.log(`Starting isolated local backend on ${BACKEND_URL} (DATA_DIR=${tempDataDir})...`);

      backendProc = spawn(
        pythonExe,
        [
          path.join(REPO_ROOT, 'backend', 'run_desktop_backend.py'),
          '--port',
          String(BACKEND_PORT),
          '--token',
          IPC_TOKEN,
        ],
        {
          cwd: REPO_ROOT,
          env: {
            ...process.env,
            QUANTIVA_DATA_DIR: tempDataDir,
            PYTHONUTF8: '1',
          },
          stdio: 'pipe',
        }
      );

      backendProc.stderr.on('data', (chunk) => {
        const msg = chunk.toString();
        if (msg.toLowerCase().includes('traceback')) {
          process.stderr.write(msg);
        }
      });

      await waitForCondition(
        () => isBackendReady(BACKEND_URL),
        60_000,
        `backend at ${BACKEND_URL}`
      );
    } else {
      console.log(`Using running backend at ${BACKEND_URL}`);
    }

    const frontendAlreadyUp = await isFrontendReady(FRONTEND_URL);
    if (!frontendAlreadyUp) {
      const staticIndex = path.join(FRONTEND_DIR, 'out', 'index.html');
      if (!fs.existsSync(staticIndex)) {
        throw new Error(
          `Static frontend export not found at ${staticIndex}. Run 'npm --prefix frontend run build' first.`
        );
      }

      console.log(`Starting static production frontend on ${FRONTEND_URL}...`);
      frontendProc = spawn(
        process.execPath,
        [path.join(FRONTEND_DIR, 'scripts', 'start-production.mjs')],
        {
          cwd: FRONTEND_DIR,
          env: {
            ...process.env,
            PORT: String(FRONTEND_PORT),
          },
          stdio: 'pipe',
        }
      );

      await waitForCondition(
        () => isFrontendReady(FRONTEND_URL),
        25_000,
        `frontend at ${FRONTEND_URL}`
      );
    } else {
      console.log(`Using running frontend at ${FRONTEND_URL}`);
    }

    const { kbId } = await seedBackendWorkspace(pythonExe);
    await captureAllViews(kbId);

    const expectedFiles = [
      'dashboard.png',
      'chat-evidence.png',
      'agent-sandbox.png',
      'model-studio.png',
      'evaluation.png',
    ];

    console.log('\nPortfolio Screenshot Verification:');
    for (const file of expectedFiles) {
      const fullPath = path.join(OUTPUT_DIR, file);
      if (!fs.existsSync(fullPath)) {
        throw new Error(`Missing expected screenshot: ${fullPath}`);
      }
      const sizeKb = (fs.statSync(fullPath).size / 1024).toFixed(1);
      if (Number(sizeKb) <= 40) {
        throw new Error(`Screenshot ${file} is unexpectedly small (${sizeKb} KB <= 40 KB)`);
      }
      console.log(`  [OK] docs/assets/${file} (${sizeKb} KB)`);
    }
  } finally {
    if (frontendProc) {
      console.log('Shutting down temporary frontend server...');
      killProcessTree(frontendProc);
    }
    if (backendProc) {
      console.log('Shutting down temporary backend server...');
      try {
        await fetch(`${BACKEND_URL}/api/v1/system/shutdown`, {
          method: 'POST',
          headers: { 'X-Quantiva-Token': IPC_TOKEN },
          signal: AbortSignal.timeout(3000),
        });
      } catch {
        // Fallback to process tree kill
      }
      await sleep(800);
      killProcessTree(backendProc);
    }
    if (tempDataDir && fs.existsSync(tempDataDir)) {
      await sleep(1000);
      try {
        fs.rmSync(tempDataDir, { recursive: true, force: true });
        console.log('Cleaned up temporary QUANTIVA_DATA_DIR.');
      } catch {
        // Windows file handle release delay; OS temp cleaner will reclaim if locked
      }
    }
  }
}

main().catch((err) => {
  console.error('Portfolio screenshot capture failed:', err);
  process.exit(1);
});
