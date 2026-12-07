"use client";

import React, { useState, useEffect } from 'react';
import {
  SlidersHorizontal,
  Server,
  Cloud,
  CheckCircle2,
  AlertTriangle,
  Play,
  Loader2,
  Check,
  ShieldCheck,
  Key,
  Eye,
  EyeOff,
  Sparkles,
  ToggleLeft,
  ToggleRight,
} from 'lucide-react';
import {
  RetrievalConfig,
  RerankerTestResult,
  getRetrievalSettings,
  updateRetrievalSettings,
  testRerankerConnection,
} from '@/lib/api';

export const RERANKER_PROVIDERS = [
  {
    id: 'cross_encoder',
    name: 'Local Cross-Encoder',
    description: 'HuggingFace sentence-transformers execution (100% offline on CPU/DirectML)',
    isLocal: true,
    defaultModel: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
    defaultUrl: '',
    badge: 'Offline',
  },
  {
    id: 'cohere',
    name: 'Cohere Rerank API',
    description: 'Managed Cohere Rerank cloud endpoint',
    isLocal: false,
    defaultModel: 'rerank-v3.5',
    defaultUrl: 'https://api.cohere.com/v1',
    badge: 'Cloud API',
  },
  {
    id: 'jina',
    name: 'Jina Rerank API',
    description: 'Managed Jina AI multilingual reranking endpoint',
    isLocal: false,
    defaultModel: 'jina-reranker-v2-base-multilingual',
    defaultUrl: 'https://api.jina.ai/v1',
    badge: 'Cloud API',
  },
  {
    id: 'openai_compatible',
    name: 'OpenAI-Compatible API',
    description: 'vLLM, Infinity, or self-hosted /v1/rerank endpoint',
    isLocal: false,
    defaultModel: 'BAAI/bge-reranker-v2-m3',
    defaultUrl: 'http://127.0.0.1:8000/v1',
    badge: 'Custom API',
  },
];

export const RERANKER_PRESETS = [
  {
    name: 'cross-encoder/ms-marco-MiniLM-L-6-v2',
    provider: 'cross_encoder',
    baseUrl: '',
    label: 'MS-Marco MiniLM-L-6-v2 (Fastest, CPU-Optimized)',
  },
  {
    name: 'BAAI/bge-reranker-base',
    provider: 'cross_encoder',
    baseUrl: '',
    label: 'BGE Reranker Base (High Accuracy, Balanced)',
  },
  {
    name: 'BAAI/bge-reranker-large',
    provider: 'cross_encoder',
    baseUrl: '',
    label: 'BGE Reranker Large (State-of-the-Art, High Precision)',
  },
  {
    name: 'rerank-v3.5',
    provider: 'cohere',
    baseUrl: 'https://api.cohere.com/v1',
    label: 'Cohere Rerank v3.5 (Cloud API)',
  },
  {
    name: 'jina-reranker-v2-base-multilingual',
    provider: 'jina',
    baseUrl: 'https://api.jina.ai/v1',
    label: 'Jina Reranker v2 Multilingual (Cloud API)',
  },
  {
    name: 'BAAI/bge-reranker-v2-m3',
    provider: 'openai_compatible',
    baseUrl: 'http://127.0.0.1:8000/v1',
    label: 'BGE Reranker v2-M3 (OpenAI-Compatible / vLLM)',
  },
];

export function RerankerConfigTab() {
  const [retrievalConfig, setRetrievalConfig] = useState<RetrievalConfig | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);

  // Form State
  const [enableReranker, setEnableReranker] = useState(true);
  const [providerType, setProviderType] = useState('cross_encoder');
  const [modelName, setModelName] = useState('cross-encoder/ms-marco-MiniLM-L-6-v2');
  const [finalTopK, setFinalTopK] = useState(8);
  const [baseUrl, setBaseUrl] = useState('');
  const [apiKey, setApiKey] = useState('');
  const [showApiKey, setShowApiKey] = useState(false);

  // Testing & Saving States
  const [isTesting, setIsTesting] = useState(false);
  const [testResult, setTestResult] = useState<RerankerTestResult | null>(null);
  const [isSaving, setIsSaving] = useState(false);
  const [saveSuccess, setSaveSuccess] = useState<string | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const isCloudProvider = providerType !== 'cross_encoder';

  // Fetch active retrieval configuration
  const loadConfig = async () => {
    setLoadingConfig(true);
    try {
      const cfg = await getRetrievalSettings();
      setRetrievalConfig(cfg);
      setEnableReranker(cfg.enable_reranking);
      if (cfg.reranker_provider) setProviderType(cfg.reranker_provider);
      if (cfg.reranker_model) setModelName(cfg.reranker_model);
      if (cfg.final_top_k) setFinalTopK(cfg.final_top_k);
      setBaseUrl(cfg.reranker_base_url || '');
    } catch (err) {
      console.warn('Failed to fetch retrieval settings:', err);
    } finally {
      setLoadingConfig(false);
    }
  };

  useEffect(() => {
    void loadConfig();
  }, []);

  const handleProviderSelect = (prov: typeof RERANKER_PROVIDERS[0]) => {
    setProviderType(prov.id);
    setModelName(prov.defaultModel);
    setBaseUrl(prov.defaultUrl);
    setTestResult(null);
  };

  const handlePresetSelect = (preset: typeof RERANKER_PRESETS[0]) => {
    setProviderType(preset.provider);
    setModelName(preset.name);
    setBaseUrl(preset.baseUrl);
    setTestResult(null);
  };

  // Test Reranker
  const handleTest = async () => {
    setIsTesting(true);
    setTestResult(null);
    try {
      const res = await testRerankerConnection({
        reranker_provider: providerType,
        reranker_model: modelName.trim(),
        base_url: isCloudProvider ? (baseUrl.trim() || undefined) : undefined,
        api_key: isCloudProvider ? (apiKey.trim() || undefined) : undefined,
      });
      setTestResult(res);
    } catch (err) {
      setTestResult({
        success: false,
        latency_ms: 0,
        provider: providerType,
        model: modelName,
        error_message: err instanceof Error ? err.message : 'Reranker test failed',
      });
    } finally {
      setIsTesting(false);
    }
  };

  // Save Reranker Settings
  const handleSave = async () => {
    setIsSaving(true);
    setSaveSuccess(null);
    setSaveError(null);
    try {
      const trimmedBaseUrl = baseUrl.trim();
      const trimmedApiKey = apiKey.trim();
      const payload: Partial<RetrievalConfig> = {
        enable_reranking: enableReranker,
        reranker_provider: providerType,
        reranker_model: modelName.trim(),
        reranker_base_url: isCloudProvider ? (trimmedBaseUrl || null) : null,
        final_top_k: finalTopK,
      };
      if (isCloudProvider && trimmedApiKey) {
        payload.reranker_api_key = trimmedApiKey;
      }
      const updated = await updateRetrievalSettings(payload);
      setRetrievalConfig(updated);
      if (trimmedApiKey) setApiKey('');
      setSaveSuccess('Reranker configuration updated and active for all queries!');
      setTimeout(() => setSaveSuccess(null), 3000);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Failed to update reranker settings');
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="space-y-8">
      {/* ── Active Reranker Form ─────────────────────────────────────────── */}
      <div className="rounded-2xl border border-white/10 bg-black/40 p-6 md:p-8 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-bold text-white tracking-tight flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-purple-400" />
              Configure Cross-Encoder Reranker
            </h2>
            <p className="text-xs text-neutral-400 mt-1">
              Rerankers score document chunks against user questions jointly, eliminating false positives from vector similarity.
            </p>
          </div>

          {/* Master Enable/Disable Toggle */}
          <button
            type="button"
            onClick={() => setEnableReranker(!enableReranker)}
            className={`inline-flex items-center gap-2 rounded-xl border px-4 py-2 text-xs font-semibold transition-all ${
              enableReranker
                ? 'border-purple-500/40 bg-purple-500/15 text-purple-300 shadow-sm shadow-purple-500/20'
                : 'border-white/10 bg-white/5 text-neutral-400 hover:text-white'
            }`}
          >
            {enableReranker ? (
              <>
                <ToggleRight className="h-4 w-4 text-purple-400" />
                Reranking Enabled
              </>
            ) : (
              <>
                <ToggleLeft className="h-4 w-4 text-neutral-500" />
                Reranking Disabled
              </>
            )}
          </button>
        </div>

        {/* Provider Selector Chips */}
        <div className="space-y-2">
          <label className="text-xs font-semibold uppercase tracking-wider text-neutral-400">
            Reranker Provider
          </label>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {RERANKER_PROVIDERS.map((prov) => {
              const selected = providerType === prov.id;
              return (
                <button
                  key={prov.id}
                  type="button"
                  onClick={() => handleProviderSelect(prov)}
                  className={`rounded-xl border p-4 text-left transition-all flex items-center justify-between ${
                    selected
                      ? 'border-purple-500 bg-purple-500/10 text-white shadow-sm shadow-purple-500/10'
                      : 'border-white/10 bg-white/[0.02] text-neutral-400 hover:border-white/20'
                  }`}
                >
                  <div className="flex items-center gap-3">
                    <div
                      className={`flex h-9 w-9 items-center justify-center rounded-lg ${
                        prov.isLocal
                          ? 'bg-teal-500/10 text-teal-400'
                          : 'bg-blue-500/10 text-blue-400'
                      }`}
                    >
                      {prov.isLocal ? <Server className="h-4 w-4" /> : <Cloud className="h-4 w-4" />}
                    </div>
                    <div>
                      <h4 className="text-xs font-semibold text-white">{prov.name}</h4>
                      <p className="text-[11px] text-neutral-400 mt-0.5">
                        {prov.description}
                      </p>
                    </div>
                  </div>
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-semibold shrink-0 ml-2 ${
                      prov.isLocal
                        ? 'bg-teal-500/10 text-teal-300 border border-teal-500/20'
                        : 'bg-blue-500/10 text-blue-300 border border-blue-500/20'
                    }`}
                  >
                    {prov.badge}
                  </span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Model Presets */}
        <div className="space-y-2">
          <label className="text-xs font-semibold uppercase tracking-wider text-neutral-400">
            Tested Model Presets
          </label>
          <div className="flex flex-wrap gap-2">
            {RERANKER_PRESETS.map((preset) => {
              const isSelected = modelName === preset.name && providerType === preset.provider;
              return (
                <button
                  key={preset.name}
                  type="button"
                  onClick={() => handlePresetSelect(preset)}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                    isSelected
                      ? 'border-purple-500 bg-purple-500/20 text-purple-300'
                      : 'border-white/10 bg-white/5 text-neutral-400 hover:border-white/20 hover:text-white'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Form Inputs */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-5 pt-2">
          {/* Model Name */}
          <div className="space-y-1.5">
            <label className="text-xs font-medium text-neutral-300">Model Name / HuggingFace ID</label>
            <input
              type="text"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
              placeholder="e.g. cross-encoder/ms-marco-MiniLM-L-6-v2"
              className="w-full rounded-xl border border-white/10 bg-neutral-900 px-3.5 py-2 text-xs text-white focus:border-purple-500 focus:outline-none font-mono"
            />
          </div>

          {/* Final Top-K Slider */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="text-xs font-medium text-neutral-300">Final Top-K Chunks to Context</label>
              <span className="font-mono text-xs text-purple-400">{finalTopK}</span>
            </div>
            <input
              type="range"
              min={2}
              max={25}
              step={1}
              value={finalTopK}
              onChange={(e) => setFinalTopK(parseInt(e.target.value, 10))}
              className="w-full accent-purple-500"
            />
            <span className="text-[10px] text-neutral-500 block">
              Highest-scoring chunks passed to the LLM context window after reranking.
            </span>
          </div>

          {/* Remote Reranker Base URL */}
          {isCloudProvider && (
            <div className="space-y-1.5">
              <label className="text-xs font-medium text-neutral-300">Endpoint Base URL</label>
              <input
                type="text"
                value={baseUrl}
                onChange={(e) => setBaseUrl(e.target.value)}
                placeholder="e.g. https://api.cohere.com/v1"
                className="w-full rounded-xl border border-white/10 bg-neutral-900 px-3.5 py-2 text-xs text-white focus:border-purple-500 focus:outline-none font-mono"
              />
            </div>
          )}

          {/* Remote Reranker API Key */}
          {isCloudProvider && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between">
                <label className="text-xs font-medium text-neutral-300">API Key</label>
                <span className="text-[10px] text-neutral-500">Stored via Windows Credential Manager</span>
              </div>
              <div className="relative">
                <input
                  type={showApiKey ? 'text' : 'password'}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder={
                    retrievalConfig?.reranker_has_api_key
                      ? 'Saved in Credential Manager (leave blank to keep)'
                      : 'Enter API Key'
                  }
                  className="w-full rounded-xl border border-white/10 bg-neutral-900 pl-3.5 pr-10 py-2 text-xs text-white focus:border-purple-500 focus:outline-none font-mono"
                />
                <button
                  type="button"
                  onClick={() => setShowApiKey(!showApiKey)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-neutral-400 hover:text-white"
                >
                  {showApiKey ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Action Controls & Testing */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-3 border-t border-white/5">
          <button
            type="button"
            onClick={handleTest}
            disabled={isTesting || !modelName.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl border border-purple-500/30 bg-purple-500/10 px-4 py-2 text-xs font-semibold text-purple-300 hover:bg-purple-500/20 disabled:opacity-50 transition-colors"
          >
            {isTesting ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            Test Reranker
          </button>

          <button
            type="button"
            onClick={handleSave}
            disabled={isSaving}
            className="inline-flex items-center gap-1.5 rounded-xl bg-purple-600 px-5 py-2 text-xs font-semibold text-white shadow-md shadow-purple-600/30 hover:bg-purple-500 disabled:opacity-50 transition-colors"
          >
            <Check className="h-3.5 w-3.5" />
            Save Reranker Settings
          </button>
        </div>

        {/* Test Result Display */}
        {testResult && (
          <div
            className={`rounded-xl border p-4 text-xs space-y-2 ${
              testResult.success
                ? 'border-purple-500/20 bg-purple-950/20 text-purple-300'
                : 'border-red-500/20 bg-red-950/20 text-red-300'
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 font-medium">
                {testResult.success ? (
                  <CheckCircle2 className="h-4 w-4 text-purple-400 shrink-0" />
                ) : (
                  <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
                )}
                {testResult.success
                  ? `Reranker Verified for ${testResult.provider} (${testResult.model})`
                  : testResult.error_message || 'Reranker test failed'}
              </span>
              <span className="font-mono text-[11px] opacity-80">{testResult.latency_ms.toFixed(0)}ms latency</span>
            </div>

            {testResult.success && (
              <p className="text-[11px] text-purple-200/90 font-mono">
                Candidate scoring and relevance ordering successfully calibrated.
              </p>
            )}
          </div>
        )}

        {saveSuccess && (
          <div className="rounded-xl border border-green-500/20 bg-green-950/20 p-3 text-xs text-green-300 flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-green-400" />
            {saveSuccess}
          </div>
        )}

        {saveError && (
          <div className="rounded-xl border border-red-500/20 bg-red-950/20 p-3 text-xs text-red-300 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-red-400" />
            {saveError}
          </div>
        )}
      </div>
    </div>
  );
}
