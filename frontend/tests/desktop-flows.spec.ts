import { expect, test, Page } from '@playwright/test';

const INITIAL_PORT_URL = 'http://127.0.0.1:8765';
const RESTARTED_PORT_URL = 'http://127.0.0.1:8766';
const INITIAL_TOKEN = 'pw-desktop-ipc-token-1';
const RESTARTED_TOKEN = 'pw-desktop-ipc-token-2';

interface DesktopMockOptions {
  failInitialHealthUntilRestart?: boolean;
  emptyOnboarding?: boolean;
  evalNoMetrics?: boolean;
  agenticPythonConversation?: boolean;
  initialKbs?: Array<Record<string, unknown>>;
}

interface DesktopMockState {
  llmConfigs: Array<Record<string, unknown>>;
  embeddingConfigs: Array<Record<string, unknown>>;
  retrievalSettings: Record<string, unknown>;
  knowledgeBases: Array<Record<string, unknown>>;
  documents: Array<Record<string, unknown>>;
  conversations: Array<Record<string, unknown>>;
  systemMode: { operating_mode: string; onboarding_completed: boolean };
  restarted: boolean;
}

const DEMO_STARTER_PROMPTS = [
  {
    id: 'demo-citation-exec-brief',
    label: 'Executive Metrics & Citations',
    category: 'citation',
    mode: 'direct',
    prompt:
      'According to Q4_2026_Executive_Brief.pdf, what were Q4 2026 ARR, Net Dollar Retention, and the SOC 2 Type II compliance audit findings? Cite exact pages.',
  },
  {
    id: 'demo-table-governance-sla',
    label: 'Governance SLA Table',
    category: 'table',
    mode: 'direct',
    prompt:
      'From AI_Security_Governance_Charter.md, summarize the Incident Response SLA table including severity levels, initial response targets, escalation owners, and remediation windows.',
  },
  {
    id: 'demo-agentic-regional-csv',
    label: 'Regional Revenue Python Analysis',
    category: 'analytics',
    mode: 'agentic',
    prompt:
      'Using Regional_Revenue_Breakdown.csv, run a Python analysis to compute total revenue by region, revenue per headcount, and average P95 latency across quarters.',
  },
];

async function installTauriAndMockBackend(
  page: Page,
  options: DesktopMockOptions = {}
): Promise<DesktopMockState> {
  const state: DesktopMockState = {
    llmConfigs: [
      {
        id: 'llm-default-1',
        name: 'Local Ollama (Qwen 2.5 7B)',
        provider_type: 'ollama',
        model_name: 'qwen2.5:7b',
        base_url: 'http://127.0.0.1:11434',
        has_api_key: false,
        temperature: 0.2,
        max_tokens: 4096,
        is_default: true,
      },
    ],
    embeddingConfigs: [
      {
        id: 'emb-default-1',
        name: 'Local Multilingual E5 Small',
        provider_type: 'sentence_transformers',
        model_name: 'intfloat/multilingual-e5-small',
        base_url: null,
        has_api_key: false,
        dimensions: 384,
        batch_size: 32,
        is_default: true,
      },
    ],
    retrievalSettings: {
      id: 'ret-1',
      name: 'Local Cross-Encoder Reranker',
      search_mode: 'hybrid',
      dense_top_k: 20,
      sparse_top_k: 20,
      rrf_k: 60,
      dense_weight: 1.0,
      sparse_weight: 1.0,
      enable_reranking: true,
      reranker_provider: 'cross_encoder',
      reranker_model: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
      reranker_base_url: null,
      reranker_has_api_key: false,
      final_top_k: 8,
      enable_agentic_mode: true,
      max_agent_iterations: 5,
      enable_python_sandbox: true,
      enable_data_analyst: true,
      citation_strictness: 'strict',
      is_default: true,
    },
    knowledgeBases:
      options.initialKbs !== undefined
        ? options.initialKbs
        : options.emptyOnboarding
          ? []
          : [
              {
                id: 'kb-1',
                name: 'Default Knowledge Base',
                description: 'Desktop workspace',
                embedding_config_id: 'emb-default-1',
                retrieval_config_id: 'ret-1',
                document_count: 0,
                chunk_count: 0,
                embedding_dimensions: 384,
                is_healthy: true,
                created_at: new Date().toISOString(),
                updated_at: new Date().toISOString(),
              },
            ],
    documents: [],
    conversations: options.agenticPythonConversation
      ? [
          {
            id: 'conv-py-1',
            knowledge_base_id: 'kb-1',
            title: 'Q3 Financial Margin Analysis',
            model_config_id: 'llm-default-1',
            created_at: '2026-10-01T12:00:00.000Z',
            updated_at: '2026-10-01T12:01:00.000Z',
          },
        ]
      : [],
    systemMode: {
      operating_mode: 'fully_local',
      onboarding_completed: !options.emptyOnboarding,
    },
    restarted: false,
  };

  await page.exposeFunction('__quantivaTestGetConnInfo', () => ({
    baseUrl: state.restarted ? RESTARTED_PORT_URL : INITIAL_PORT_URL,
    ipcToken: state.restarted ? RESTARTED_TOKEN : INITIAL_TOKEN,
  }));

  await page.exposeFunction('__quantivaTestRestartBackend', () => {
    state.restarted = true;
    return true;
  });

  await page.addInitScript(() => {
    const w = window as unknown as {
      __TAURI_INTERNALS__?: {
        invoke: (cmd: string, args?: Record<string, unknown>) => Promise<unknown>;
      };
      __quantivaTestGetConnInfo: () => Promise<{ baseUrl: string; ipcToken: string }>;
      __quantivaTestRestartBackend: () => Promise<boolean>;
    };
    w.__TAURI_INTERNALS__ = {
      invoke: async (cmd: string) => {
        if (cmd === 'get_backend_connection_info') {
          return await w.__quantivaTestGetConnInfo();
        }
        if (cmd === 'restart_backend') {
          return await w.__quantivaTestRestartBackend();
        }
        if (cmd === 'open_data_folder') {
          return null;
        }
        return null;
      },
    };
  });

  await page.route('**/api/v1/**', async (route) => {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname;
    const method = req.method();
    const headers = req.headers();
    const expectedToken = state.restarted ? RESTARTED_TOKEN : INITIAL_TOKEN;
    const json = (data: unknown, status = 200) =>
      route.fulfill({
        status,
        contentType: 'application/json',
        body: JSON.stringify(data),
      });

    if (path.endsWith('/system/health')) {
      if (options.failInitialHealthUntilRestart && !state.restarted) {
        return json(
          {
            status: 'degraded',
            app_version: '1.0.0',
            startup_status: 'initializing',
            sqlite_status: 'connected',
            vector_store_status: 'starting',
          },
          200
        );
      }
      return json({
        status: 'ok',
        app_version: '1.0.0',
        startup_status: 'ready',
        sqlite_status: 'connected',
        vector_store_status: 'connected',
      });
    }

    // Enforce X-Quantiva-Token on all non-health endpoints
    if (headers['x-quantiva-token'] !== expectedToken) {
      return json({ detail: 'Missing or invalid X-Quantiva-Token' }, 401);
    }

    if (path.endsWith('/system/mode')) {
      if (method === 'PUT') {
        const body = req.postDataJSON() as {
          operating_mode: string;
          onboarding_completed?: boolean;
        };
        state.systemMode = {
          operating_mode: body.operating_mode,
          onboarding_completed:
            body.onboarding_completed ?? state.systemMode.onboarding_completed,
        };
      }
      return json(state.systemMode);
    }

    if (path.endsWith('/system/hardware')) {
      return json({
        hardware: {
          cpu_model: 'AMD Ryzen 9 7950X',
          physical_cores: 16,
          logical_cores: 32,
          ram_total_gb: 32.0,
          ram_available_gb: 20.0,
          disk_free_gb: 250.0,
          gpus: [],
          detection_errors: [],
        },
        recommendation: {
          tier: 'balanced',
          description: 'Balanced local inference',
          llm_models: ['qwen2.5:7b', 'qwen2.5:3b'],
          embedding_models: ['intfloat/multilingual-e5-small'],
          reranker_models: ['cross-encoder/ms-marco-MiniLM-L-6-v2'],
          rationale: '32 GB RAM available.',
        },
      });
    }

    if (path.endsWith('/settings/storage')) {
      return json({
        current_data_dir: 'C:\\Users\\Test\\AppData\\Local\\Quantiva',
        database_path: 'C:\\Users\\Test\\AppData\\Local\\Quantiva\\quantiva.db',
        disk_total_bytes: 500 * 1024 ** 3,
        disk_free_bytes: 250 * 1024 ** 3,
        documents_count: state.documents.length,
        database_size_bytes: 1024 * 1024,
        vector_store_size_bytes: 2 * 1024 * 1024,
      });
    }

    if (path.endsWith('/models/ollama/status')) {
      return json({
        installed: true,
        running: true,
        base_url: 'http://127.0.0.1:11434',
        models: [{ name: 'qwen2.5:7b', size_bytes: 4_000_000_000, parameter_size: '7B' }],
      });
    }

    if (path.endsWith('/models/llm')) {
      if (method === 'POST') {
        const body = req.postDataJSON() as Record<string, unknown>;
        const created = {
          id: `llm-${state.llmConfigs.length + 1}`,
          name: body.name,
          provider_type: body.provider_type,
          model_name: body.model_name,
          base_url: body.base_url ?? null,
          has_api_key: Boolean(body.api_key),
          temperature: body.temperature ?? 0.2,
          max_tokens: body.max_tokens ?? 4096,
          is_default: Boolean(body.is_default),
        };
        state.llmConfigs.push(created);
        return json(created, 201);
      }
      return json(state.llmConfigs);
    }

    if (path.endsWith('/models/embeddings')) {
      if (method === 'POST') {
        const body = req.postDataJSON() as Record<string, unknown>;
        const created = {
          id: `emb-${state.embeddingConfigs.length + 1}`,
          name: body.name,
          provider_type: body.provider_type,
          model_name: body.model_name,
          base_url: body.base_url ?? null,
          has_api_key: Boolean(body.api_key),
          dimensions: body.dimensions ?? 384,
          batch_size: body.batch_size ?? 32,
          is_default: Boolean(body.is_default),
        };
        state.embeddingConfigs.push(created);
        return json(created, 201);
      }
      return json(state.embeddingConfigs);
    }

    if (path.endsWith('/settings/retrieval')) {
      if (method === 'PUT') {
        const body = req.postDataJSON() as Record<string, unknown>;
        state.retrievalSettings = {
          ...state.retrievalSettings,
          ...body,
          reranker_has_api_key:
            Boolean(body.reranker_api_key) ||
            Boolean(state.retrievalSettings.reranker_has_api_key),
        };
        delete state.retrievalSettings.reranker_api_key;
      }
      return json(state.retrievalSettings);
    }

    if (path.endsWith('/knowledge-bases/seed-demo') && method === 'POST') {
      await new Promise((resolve) => setTimeout(resolve, 50));
      const existingKb = state.knowledgeBases.find((kb) => kb.id === 'kb-enterprise-demo');
      const now = new Date().toISOString();
      const demoKb = existingKb ?? {
        id: 'kb-enterprise-demo',
        name: 'Quantiva Enterprise Demo',
        description:
          'Pre-indexed enterprise workspace with Q4 executive brief, governance SLAs, and regional revenue CSV.',
        embedding_config_id: 'emb-default-1',
        embedding_provider: 'sentence_transformers',
        embedding_model_name: 'intfloat/multilingual-e5-small',
        embedding_dimensions: 384,
        retrieval_config_id: 'ret-1',
        document_count: 3,
        chunk_count: 18,
        vector_collection_name: 'kb_enterprise_demo',
        is_healthy: true,
        reindex_required: false,
        created_at: now,
        updated_at: now,
      };

      if (!existingKb) {
        state.knowledgeBases.push(demoKb);
        state.documents.push(
          {
            id: 'doc-demo-1',
            knowledge_base_id: 'kb-enterprise-demo',
            filename: 'Q4_2026_Executive_Brief.pdf',
            file_type: 'pdf',
            file_size_bytes: 245760,
            status: 'READY',
            chunk_count: 8,
            created_at: now,
          },
          {
            id: 'doc-demo-2',
            knowledge_base_id: 'kb-enterprise-demo',
            filename: 'Regional_Revenue_Breakdown.csv',
            file_type: 'csv',
            file_size_bytes: 18432,
            status: 'READY',
            chunk_count: 5,
            created_at: now,
          },
          {
            id: 'doc-demo-3',
            knowledge_base_id: 'kb-enterprise-demo',
            filename: 'AI_Security_Governance_Charter.md',
            file_type: 'md',
            file_size_bytes: 14336,
            status: 'READY',
            chunk_count: 5,
            created_at: now,
          }
        );
      }

      return json({
        ...demoKb,
        status: 'ready',
        already_existed: Boolean(existingKb),
        knowledge_base: demoKb,
        starter_prompts: DEMO_STARTER_PROMPTS,
      });
    }

    if (path.endsWith('/knowledge-bases')) {
      if (method === 'POST') {
        const body = req.postDataJSON() as Record<string, unknown>;
        const kb = {
          id: `kb-${state.knowledgeBases.length + 1}`,
          name: body.name,
          description: body.description ?? null,
          embedding_config_id: body.embedding_config_id ?? 'emb-default-1',
          retrieval_config_id: 'ret-1',
          document_count: 0,
          chunk_count: 0,
          embedding_dimensions: 384,
          is_healthy: true,
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        state.knowledgeBases.push(kb);
        return json(kb, 201);
      }
      return json(state.knowledgeBases);
    }

    const kbDocsMatch = path.match(/\/knowledge-bases\/([^/]+)\/documents$/);
    if (kbDocsMatch) {
      const kbId = kbDocsMatch[1];
      return json(state.documents.filter((d) => d.knowledge_base_id === kbId));
    }

    const kbUploadMatch = path.match(/\/knowledge-bases\/([^/]+)\/documents\/upload$/);
    if (kbUploadMatch && method === 'POST') {
      const kbId = kbUploadMatch[1];
      const doc = {
        id: `doc-${state.documents.length + 1}`,
        knowledge_base_id: kbId,
        filename: 'quarterly-report.txt',
        file_type: 'txt',
        file_size_bytes: 2048,
        status: 'READY',
        chunk_count: 4,
        created_at: new Date().toISOString(),
      };
      state.documents.push(doc);
      return json({
        uploaded: [{ id: doc.id, filename: doc.filename, status: 'READY' }],
        failed: [],
        total_uploaded: 1,
        total_failed: 0,
      });
    }

    if (path.endsWith('/jobs')) {
      return json([]);
    }

    if (path.endsWith('/conversations')) {
      if (method === 'POST') {
        const body = req.postDataJSON() as Record<string, unknown>;
        const now = new Date().toISOString();
        const created = {
          id: `conv-${state.conversations.length + 1}`,
          knowledge_base_id: String(body.knowledge_base_id || 'kb-1'),
          title: String(body.title || 'New Conversation'),
          model_config_id: body.model_config_id ?? null,
          created_at: now,
          updated_at: now,
        };
        state.conversations.unshift(created);
        return json(created, 201);
      }
      const kbIdFilter = url.searchParams.get('kb_id');
      const filtered = kbIdFilter
        ? state.conversations.filter((c) => c.knowledge_base_id === kbIdFilter)
        : state.conversations;
      return json(filtered);
    }

    const convAskMatch = path.match(/\/conversations\/([^/]+)\/ask$/);
    if (convAskMatch && method === 'POST') {
      const sseEvents = [
        `event: status\ndata: ${JSON.stringify({ stage: 'Searching Dense & FTS5 Indexes…' })}`,
        `event: sources\ndata: ${JSON.stringify([
          {
            chunk_id: 'chk-demo-1',
            content:
              'Q4 2026 ARR reached $48.6M (+38% YoY) with 124% Net Dollar Retention and zero critical SOC 2 Type II audit exceptions.',
            score: 0.96,
            metadata: {
              source_file: 'Q4_2026_Executive_Brief.pdf',
              page_number: 2,
            },
            final_rank: 1,
          },
        ])}`,
        `event: citations\ndata: ${JSON.stringify([
          {
            marker: '[1]',
            index: 1,
            chunk_id: 'chk-demo-1',
            document_id: 'doc-demo-1',
            source_file: 'Q4_2026_Executive_Brief.pdf',
            page_number: 2,
            quote_snippet:
              'Q4 2026 ARR reached $48.6M with 124% NDR and zero critical SOC 2 exceptions.',
          },
        ])}`,
        `event: token_delta\ndata: ${JSON.stringify({
          text: 'Q4 2026 ARR reached $48.6M with 124% NDR and zero critical SOC 2 exceptions [1].',
        })}`,
        `event: done\ndata: ${JSON.stringify({ latency_ms: 145 })}`,
      ];
      return route.fulfill({
        status: 200,
        contentType: 'text/event-stream',
        body: `${sseEvents.join('\n\n')}\n\n`,
      });
    }

    const convMessagesMatch = path.match(/\/conversations\/([^/]+)\/messages$/);
    if (convMessagesMatch) {
      if (options.agenticPythonConversation && convMessagesMatch[1] === 'conv-py-1') {
        return json([
          {
            id: 'msg-user-1',
            conversation_id: 'conv-py-1',
            role: 'user',
            content: 'Compute the Q1-Q3 total revenue and verify sandbox isolation.',
            created_at: '2026-10-01T12:00:10.000Z',
          },
          {
            id: 'msg-asst-1',
            conversation_id: 'conv-py-1',
            role: 'assistant',
            content: 'Total Q1–Q3 revenue is **415.8 USD_M** [1].',
            reasoning_trace: {
              thoughts: [
                'Extracting quarterly figures and computing totals in the AST-verified Python sandbox.',
              ],
              tool_calls: [
                {
                  tool: 'run_python_analysis',
                  input: {
                    code: "revenues = [124.5, 139.0, 152.3]\ntotal_rev = round(sum(revenues), 1)\nprint(f'QuarterSum | {total_rev} USD_M')",
                  },
                  output: JSON.stringify({
                    duration_ms: 14.2,
                    error: null,
                    exit_code: 0,
                    stderr: '',
                    stdout: 'QuarterSum | 415.8 USD_M\n',
                    success: true,
                    timed_out: false,
                  }),
                },
                {
                  tool: 'run_python_analysis',
                  input: {
                    code: "import subprocess\nsubprocess.run(['whoami'])",
                  },
                  output: JSON.stringify({
                    duration_ms: 0.4,
                    error:
                      "SandboxSecurityError: Import of 'subprocess' is disallowed by LocalPythonSandbox AST policy",
                    exit_code: null,
                    stderr: '',
                    stdout: '',
                    success: false,
                    timed_out: false,
                  }),
                },
              ],
            },
            citations: [
              {
                index: 1,
                marker: '[1]',
                chunk_id: 'chk-1',
                source_file: 'q3-report.pdf',
                page_number: 4,
                quote: 'Quarterly revenues: 124.5, 139.0, 152.3',
              },
            ],
            retrieved_chunks: [
              {
                chunk_id: 'chk-1',
                document_id: 'doc-1',
                content: 'Quarterly revenues: 124.5, 139.0, 152.3',
                score: 0.94,
                source_file: 'q3-report.pdf',
                page_number: 4,
              },
            ],
            latency_ms: 840,
            model_used: 'qwen2.5:7b',
            created_at: '2026-10-01T12:00:15.000Z',
          },
        ]);
      }
      return json([]);
    }

    if (path.endsWith('/evaluation/runs')) {
      if (options.evalNoMetrics) {
        return json([
          {
            id: 'eval-run-1',
            knowledge_base_id: 'kb-1',
            name: 'Empty Generation Eval',
            status: 'COMPLETED',
            strategies_evaluated: ['hybrid'],
            strategy_results: {
              best_strategy: 'hybrid',
              scorecard: [
                {
                  strategy: 'hybrid',
                  display_name: 'Hybrid RRF',
                  'recall@5': 0.85,
                  'precision@5': 0.6,
                  mrr: 0.75,
                  'ndcg@5': 0.81,
                },
              ],
            },
            generation_metrics: null,
            telemetry: null,
            benchmark_dataset_count: 5,
            created_at: new Date().toISOString(),
          },
        ]);
      }
      return json([]);
    }

    if (path.includes('/evaluation/benchmarks/default')) {
      return json([]);
    }

    if (path.endsWith('/dashboard/stats')) {
      return json({
        documents_count: state.documents.length,
        chunks_count: 0,
        knowledge_bases_count: state.knowledgeBases.length,
      });
    }

    return json({});
  });

  return state;
}

test('BackendStartupGate transitions to ready and recovers via Retry Startup after simulated restart', async ({
  page,
}) => {
  await page.clock.install();
  await installTauriAndMockBackend(page, { failInitialHealthUntilRestart: true });

  await page.goto('/dashboard/');
  await expect(page.getByText('Connecting to Quantiva desktop backend…')).toBeVisible();

  // Fast-forward past the 90s cold-start deadline to reveal the failure + Retry action
  await page.clock.fastForward(91_000);
  await expect(page.getByRole('heading', { name: 'Backend Startup Failure' })).toBeVisible();

  // Clicking Retry Startup triggers Tauri restart_backend and reconnects cleanly
  await page.getByRole('button', { name: 'Retry Startup' }).click();
  await page.clock.runFor(500);

  await expect(page.getByRole('heading', { name: 'Backend Startup Failure' })).toHaveCount(0);
  await expect(page.getByText('Document Intelligence', { exact: true })).toBeVisible();
});

test('FirstLaunchWizard completes onboarding with valid providers and zero retired gemini-1.5-flash', async ({
  page,
}) => {
  const state = await installTauriAndMockBackend(page, { emptyOnboarding: true });

  await page.goto('/dashboard/');
  await expect(page.getByRole('heading', { name: 'Welcome to Quantiva' })).toBeVisible();

  // Step 1 -> Step 2 (select Cloud API Mode to inspect Gemini default model)
  await page.getByRole('heading', { name: 'Cloud API Mode' }).click();
  await page.getByRole('button', { name: 'Next Step' }).click();

  const modelInput = page.locator('input[value^="gemini-"]');
  await expect(modelInput).toBeVisible();
  const modelValue = await modelInput.inputValue();
  expect(modelValue).not.toContain('gemini-1.5-flash');
  expect(modelValue).toBe('gemini-3.5-flash-lite');

  await page.getByPlaceholder(/Enter your AI Studio \(Gemini\) API key/i).fill('AIza-test-onboarding');

  // Step 2 -> Step 3
  await page.getByRole('button', { name: 'Next Step' }).click();
  await page.getByPlaceholder(/e\.g\. Research Papers/i).fill('Audit Desktop KB');
  await page.getByRole('button', { name: 'Complete Setup & Launch' }).click();

  await expect(page.getByRole('heading', { name: 'Welcome to Quantiva' })).toHaveCount(0);
  expect(state.knowledgeBases.some((kb) => kb.name === 'Audit Desktop KB')).toBe(true);
  expect(state.systemMode).toEqual({
    operating_mode: 'cloud',
    onboarding_completed: true,
  });
});

test('Knowledge Base creation and Document Manager upload render READY status and file_size_bytes', async ({
  page,
}) => {
  const state = await installTauriAndMockBackend(page);

  await page.goto('/knowledge-bases/');
  await page.getByRole('button', { name: 'New Knowledge Base' }).click();
  await page.getByPlaceholder(/e\.g\. Legal Contracts 2026/i).fill('Release Gate KB');
  await page.getByRole('button', { name: 'Create Knowledge Base' }).click();

  await expect(page.getByText('Release Gate KB')).toBeVisible();
  expect(state.knowledgeBases.some((kb) => kb.name === 'Release Gate KB')).toBe(true);

  await page.goto('/documents/');
  await page.locator('input[type="file"]').setInputFiles({
    name: 'quarterly-report.txt',
    mimeType: 'text/plain',
    buffer: Buffer.from('A'.repeat(2048)),
  });

  await expect(page.getByText('quarterly-report.txt')).toBeVisible();
  await expect(page.getByText('2.0 KB')).toBeVisible();
  await expect(page.getByText('Ready', { exact: true })).toBeVisible();
});

test('Model Studio LLM, Embedding, and Reranker saves preserve temperature, max_tokens, base_url, and api_key', async ({
  page,
}) => {
  const state = await installTauriAndMockBackend(page);

  await page.goto('/models/');

  // 1. LLM Config Tab
  await page.getByRole('button', { name: /OpenAI-Compatible API/i }).first().click();
  await page.getByPlaceholder('e.g. Primary Qwen 7B, Gemini Flash Fast').fill('Custom Gateway LLM');
  await page.getByPlaceholder('e.g. http://127.0.0.1:11434').fill('https://llm.example.com/v1');
  await page.getByPlaceholder('Enter secret API key').fill('sk-llm-secret');
  const rangeInputs = page.locator('input[type="range"]');
  await rangeInputs.nth(0).fill('0.55');
  await rangeInputs.nth(1).fill('8192');
  await page.getByRole('button', { name: 'Save Configuration' }).click();

  await expect(page.getByText(/saved successfully/i)).toBeVisible();
  const savedLlm = state.llmConfigs.find((c) => c.name === 'Custom Gateway LLM');
  expect(savedLlm).toBeTruthy();
  expect(savedLlm?.temperature).toBe(0.55);
  expect(savedLlm?.max_tokens).toBe(8192);
  expect(savedLlm?.base_url).toBe('https://llm.example.com/v1');
  expect(savedLlm?.has_api_key).toBe(true);

  // 2. Embedding Config Tab
  await page.getByRole('button', { name: /Vector Embeddings/i }).click();
  await page.getByRole('button', { name: /OpenAI \/ Compatible API/i }).click();
  await page.getByPlaceholder('e.g. http://127.0.0.1:11434').fill('https://embed.example.com/v1');
  await page.getByPlaceholder('Enter API Key').fill('sk-emb-secret');
  await page.getByRole('button', { name: 'Save Configuration' }).click();

  await expect(page.getByText(/saved!/i)).toBeVisible();
  const savedEmb = state.embeddingConfigs.find(
    (c) => c.base_url === 'https://embed.example.com/v1'
  );
  expect(savedEmb).toBeTruthy();
  expect(savedEmb?.has_api_key).toBe(true);

  // 3. Reranker Config Tab
  await page.getByRole('button', { name: /Cross-Encoder Reranker/i }).click();
  await page.getByRole('button', { name: /Cohere Rerank API/i }).click();
  await page.getByPlaceholder('e.g. https://api.cohere.com/v1').fill('https://api.cohere.com/v1');
  await page.getByPlaceholder(/Enter API Key|Saved in Credential Manager/i).fill('cohere-secret-key');
  await page.getByRole('button', { name: 'Save Reranker Settings' }).click();

  await expect(page.getByText(/Reranker configuration updated/i)).toBeVisible();
  expect(state.retrievalSettings.reranker_provider).toBe('cohere');
  expect(state.retrievalSettings.reranker_base_url).toBe('https://api.cohere.com/v1');
  expect(state.retrievalSettings.reranker_has_api_key).toBe(true);
});

test('Eval dashboard renders honest N/A and Not Run empty states when metrics are absent', async ({
  page,
}) => {
  await installTauriAndMockBackend(page, { evalNoMetrics: true });

  await page.goto('/eval/');
  await expect(page.getByText('Empty Generation Eval').first()).toBeVisible();

  await expect(page.getByText('Not Run')).toBeVisible();
  await expect(page.getByText('N/A')).toHaveCount(3);
  await expect(page.getByText('100%')).toHaveCount(0);
  await expect(page.getByText('18.4 ms')).toHaveCount(0);
  await expect(page.getByText('+0.0 MB')).toHaveCount(0);
});

test('Agentic chat message renders Sandboxed Python Execution badge, code snippet, stdout, and AST policy block with zero console errors', async ({
  page,
}) => {
  const consoleErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
    }
  });
  page.on('pageerror', (err) => {
    consoleErrors.push(err.message);
  });

  await installTauriAndMockBackend(page, { agenticPythonConversation: true });

  await page.goto('/chat/');
  const traceToggle = page.getByRole('button', { name: /Agent Reasoning & Tool Trace/i });
  await expect(traceToggle).toBeVisible();
  await traceToggle.click();

  await expect(
    page.getByText('Sandboxed Python Execution · AST-Verified · 512 MiB Cap').first()
  ).toBeVisible();
  await expect(page.getByText('total_rev = round(sum(revenues), 1)')).toBeVisible();
  await expect(page.getByText('QuarterSum | 415.8 USD_M')).toBeVisible();
  await expect(page.getByText('{"duration_ms"')).toHaveCount(0);

  const copyCodeBtn = page.getByRole('button', { name: 'Copy Code' }).first();
  await expect(copyCodeBtn).toBeVisible();
  await copyCodeBtn.click();
  await expect(page.getByRole('button', { name: 'Copied' }).first()).toBeVisible();

  await expect(page.getByText('Blocked by AST Security Policy')).toBeVisible();
  await expect(
    page.getByText(/Import of 'subprocess' is disallowed by LocalPythonSandbox AST policy/i)
  ).toBeVisible();

  expect(consoleErrors).toEqual([]);
});

test('loads sample enterprise workspace and runs a starter prompt chip in chat', async ({
  page,
}) => {
  const consoleErrors: string[] = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
    }
  });
  page.on('pageerror', (err) => {
    consoleErrors.push(err.message);
  });

  await installTauriAndMockBackend(page, { initialKbs: [] });

  await page.goto('/knowledge-bases/');
  const loadDemoBtn = page.getByRole('button', { name: 'Load Sample Enterprise Docs' });
  await expect(loadDemoBtn).toBeVisible();
  await loadDemoBtn.click();

  await expect(page).toHaveURL(/\/chat\/\?kbId=kb-enterprise-demo/);
  await expect(
    page.getByRole('heading', { name: 'Chat with Quantiva Enterprise Demo' })
  ).toBeVisible();

  await expect(page.getByText('Executive Metrics & Citations')).toBeVisible();
  await expect(page.getByText('Governance SLA Table')).toBeVisible();
  await expect(page.getByText('Regional Revenue Python Analysis')).toBeVisible();

  await page.getByTestId('starter-prompt-chip-demo-citation-exec-brief').click();

  await expect(
    page.getByText(/According to Q4_2026_Executive_Brief\.pdf, what were Q4 2026 ARR/i)
  ).toBeVisible();
  await expect(
    page.getByText(/Q4 2026 ARR reached \$48\.6M with 124% NDR/i)
  ).toBeVisible();

  expect(consoleErrors).toEqual([]);
});
