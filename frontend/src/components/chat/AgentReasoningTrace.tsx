"use client";

import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code,
  Copy,
  Search,
  ShieldAlert,
  ShieldCheck,
  Terminal,
} from 'lucide-react';

export interface ToolCall {
  tool: string;
  input: Record<string, unknown> | string;
  output?: string | Record<string, unknown> | null;
}

export interface ReasoningTraceData {
  reasoning?: string;
  thoughts?: string[];
  tool_calls?: ToolCall[];
  steps?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

interface AgentReasoningTraceProps {
  reasoning?: string | null;
  reasoningTrace?: ReasoningTraceData | null;
  defaultOpen?: boolean;
  isStreaming?: boolean;
}

interface NormalizedToolCall {
  id: string;
  tool: string;
  input: Record<string, unknown> | string;
  output?: string | Record<string, unknown> | null;
}

type SandboxObservationStatus = 'empty' | 'success' | 'blocked' | 'runtime_error';

interface ParsedSandboxObservation {
  status: SandboxObservationStatus;
  stdout: string;
  stderr: string;
  errorMessage: string;
  durationMs: number | null;
}

const AST_SECURITY_BLOCK_PATTERN =
  /\b(ast\b|security|policy|sandbox\s*(?:violation|error|block|reject|policy|security)|violation|disallowed|forbidden|prohibited|not\s+allowed|not\s+permitted|access\s+denied|blocked|unsafe|restricted|allowlist|whitelist|denylist|blacklist|file\s+escape|path\s+traversal|path\s+escape|dunder|__import__|import\s+['"`]?(?:os|sys|subprocess|socket|shutil|pathlib|ctypes|importlib)|call\s+to\s+['"`]?(?:open|eval|exec|compile|__import__))/i;

const PLAIN_TEXT_AST_BLOCK_PATTERN =
  /(?:^|\b)(?:ast\s+(?:security|validation|policy|check|error)|sandbox\s*(?:security|violation|policy)|security\s*(?:policy|violation|error)|blocked\s+by\s+(?:ast|sandbox|security|policy)|(?:disallowed|forbidden|prohibited|unsafe|blocked)\s+(?:import|module|call|builtin|attribute|syntax|operation|file|path)|(?:import|module|call|function|open)\b[^\n]{0,60}\b(?:not\s+allowed|not\s+permitted|forbidden|disallowed|blocked|rejected)|file\s+escape|path\s+(?:escape|traversal))/i;

const PYTHON_TOKEN_REGEX =
  /(#[^\n]*)|((?:[fFrRbBuU]{0,2})(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'))|\b(import|from|as|def|return|if|elif|else|for|while|in|not|and|or|is|None|True|False|with|try|except|finally|raise|class|lambda|pass|break|continue|yield)\b|\b(print|sum|len|round|min|max|abs|sorted|range|enumerate|zip|dict|list|set|tuple|float|int|str|any|all)\b|\b(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g;

function highlightPythonSnippet(code: string): React.ReactNode {
  const nodes: React.ReactNode[] = [];
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  PYTHON_TOKEN_REGEX.lastIndex = 0;

  while ((match = PYTHON_TOKEN_REGEX.exec(code)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(code.slice(lastIndex, match.index));
    }

    const tokenText = match[0];
    const tokenKey = `tok-${match.index}`;

    if (match[1] !== undefined) {
      nodes.push(
        <span key={tokenKey} className="text-neutral-500 italic">
          {tokenText}
        </span>,
      );
    } else if (match[2] !== undefined) {
      nodes.push(
        <span key={tokenKey} className="text-amber-300">
          {tokenText}
        </span>,
      );
    } else if (match[3] !== undefined) {
      nodes.push(
        <span key={tokenKey} className="text-purple-400 font-semibold">
          {tokenText}
        </span>,
      );
    } else if (match[4] !== undefined) {
      nodes.push(
        <span key={tokenKey} className="text-sky-300">
          {tokenText}
        </span>,
      );
    } else if (match[5] !== undefined) {
      nodes.push(
        <span key={tokenKey} className="text-teal-300">
          {tokenText}
        </span>,
      );
    } else {
      nodes.push(tokenText);
    }

    lastIndex = match.index + tokenText.length;
  }

  if (lastIndex === 0) {
    return code;
  }
  if (lastIndex < code.length) {
    nodes.push(code.slice(lastIndex));
  }
  return nodes;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function tryParseJsonRecord(raw: string): Record<string, unknown> | null {
  const trimmed = raw.trim();
  if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) {
    return null;
  }
  try {
    const parsed: unknown = JSON.parse(trimmed);
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function isPythonSandboxTool(
  toolName: string,
  input: Record<string, unknown> | string,
): boolean {
  const lower = toolName.toLowerCase();
  if (
    lower === 'run_python_analysis' ||
    lower.includes('python') ||
    lower.includes('sandbox') ||
    lower.includes('analyst')
  ) {
    return true;
  }
  if (isRecord(input) && typeof input.code === 'string') {
    return true;
  }
  if (typeof input === 'string') {
    const parsed = tryParseJsonRecord(input);
    if (parsed && typeof parsed.code === 'string') {
      return true;
    }
  }
  return false;
}

function extractPythonSnippet(input: Record<string, unknown> | string): string {
  if (typeof input === 'string') {
    const parsed = tryParseJsonRecord(input);
    if (parsed) {
      const candidate =
        parsed.code ?? parsed.script ?? parsed.python_code ?? parsed.source ?? parsed.expression;
      if (typeof candidate === 'string') {
        return candidate.replace(/\r?\n$/, '');
      }
    }
    return input.replace(/\r?\n$/, '');
  }

  const candidate =
    input.code ?? input.script ?? input.python_code ?? input.source ?? input.expression;
  if (typeof candidate === 'string') {
    return candidate.replace(/\r?\n$/, '');
  }
  return JSON.stringify(input, null, 2);
}

function stripTrailingNewline(text: string): string {
  return text.replace(/\r?\n$/, '');
}

function parseSandboxObservation(
  rawOutput: string | Record<string, unknown> | null | undefined,
): ParsedSandboxObservation {
  if (rawOutput === undefined || rawOutput === null || rawOutput === '') {
    return {
      status: 'empty',
      stdout: '',
      stderr: '',
      errorMessage: '',
      durationMs: null,
    };
  }

  const record =
    typeof rawOutput === 'string' ? tryParseJsonRecord(rawOutput) : isRecord(rawOutput) ? rawOutput : null;

  if (record) {
    const stdout = typeof record.stdout === 'string' ? stripTrailingNewline(record.stdout) : '';
    const stderr = typeof record.stderr === 'string' ? stripTrailingNewline(record.stderr) : '';
    const rawDuration = record.duration_ms ?? record.execution_time_ms;
    const durationMs =
      typeof rawDuration === 'number' && Number.isFinite(rawDuration) ? rawDuration : null;

    const violations = Array.isArray(record.violations)
      ? record.violations.filter((v): v is string => typeof v === 'string')
      : [];
    const errorParts = [
      typeof record.error_type === 'string' ? record.error_type : '',
      typeof record.error === 'string' ? record.error : '',
      typeof record.blocked_reason === 'string' ? record.blocked_reason : '',
      ...violations,
    ].filter((part) => part.trim().length > 0);

    const combinedError = errorParts.join(': ') || stderr;
    const explicitBlock =
      record.blocked === true ||
      record.ast_blocked === true ||
      record.policy_violation === true ||
      record.security_violation === true ||
      violations.length > 0;

    const explicitSuccess = record.success === true || record.ok === true;
    const explicitFailure =
      record.success === false ||
      record.ok === false ||
      record.timed_out === true ||
      (typeof record.exit_code === 'number' && record.exit_code !== 0) ||
      (typeof record.returncode === 'number' && record.returncode !== 0) ||
      (!explicitSuccess && errorParts.length > 0);

    if (explicitBlock || (explicitFailure && AST_SECURITY_BLOCK_PATTERN.test(combinedError))) {
      return {
        status: 'blocked',
        stdout,
        stderr,
        errorMessage:
          combinedError ||
          'Execution rejected by LocalPythonSandbox AST security policy.',
        durationMs,
      };
    }

    if (explicitFailure) {
      const timeoutMsg =
        record.timed_out === true && !combinedError
          ? 'Python sandbox execution timed out.'
          : combinedError || 'Python sandbox execution failed.';
      return {
        status: 'runtime_error',
        stdout,
        stderr,
        errorMessage: timeoutMsg,
        durationMs,
      };
    }

    let fallbackResult = stdout;
    if (!fallbackResult) {
      const altValue = record.result ?? record.return_value ?? record.output ?? record.value;
      if (typeof altValue === 'string') {
        fallbackResult = stripTrailingNewline(altValue);
      } else if (altValue !== undefined && altValue !== null) {
        fallbackResult = JSON.stringify(altValue, null, 2);
      }
    }

    return {
      status: 'success',
      stdout: fallbackResult,
      stderr,
      errorMessage: '',
      durationMs,
    };
  }

  const plainText = stripTrailingNewline(String(rawOutput));
  if (PLAIN_TEXT_AST_BLOCK_PATTERN.test(plainText)) {
    return {
      status: 'blocked',
      stdout: '',
      stderr: '',
      errorMessage: plainText,
      durationMs: null,
    };
  }

  return {
    status: 'success',
    stdout: plainText,
    stderr: '',
    errorMessage: '',
    durationMs: null,
  };
}

function normalizeRawToolItem(
  rawItem: unknown,
  index: number,
): NormalizedToolCall | null {
  if (!isRecord(rawItem)) {
    return null;
  }

  const rawTool =
    rawItem.tool ?? rawItem.tool_name ?? rawItem.action ?? rawItem.name;
  if (typeof rawTool !== 'string' || rawTool.trim().length === 0) {
    return null;
  }

  const normalizedName = rawTool.trim();
  const lowerName = normalizedName.toLowerCase();
  if (lowerName === 'final_answer' || lowerName === 'finish' || lowerName === 'none') {
    return null;
  }

  const rawInput =
    rawItem.input ??
    rawItem.arguments ??
    rawItem.args ??
    rawItem.action_input ??
    (typeof rawItem.code === 'string' ? { code: rawItem.code } : {});

  const normalizedInput: Record<string, unknown> | string =
    typeof rawInput === 'string' || isRecord(rawInput)
      ? rawInput
      : { value: rawInput };

  const rawOutput =
    rawItem.output ?? rawItem.observation ?? rawItem.result ?? null;
  const normalizedOutput: string | Record<string, unknown> | null =
    rawOutput === null ||
    rawOutput === undefined ||
    typeof rawOutput === 'string' ||
    isRecord(rawOutput)
      ? rawOutput
      : JSON.stringify(rawOutput, null, 2);

  return {
    id: `${normalizedName}-${index}`,
    tool: normalizedName,
    input: normalizedInput,
    output: normalizedOutput,
  };
}

function normalizeTracePayload(
  reasoning?: string | null,
  reasoningTrace?: ReasoningTraceData | null,
): {
  rawReasoning: string | undefined;
  thoughts: string[];
  toolCalls: NormalizedToolCall[];
} {
  let effectiveTrace: ReasoningTraceData | null | undefined = reasoningTrace;
  let effectiveReasoning: string | undefined =
    (typeof reasoning === 'string' && reasoning.length > 0 ? reasoning : undefined) ??
    (typeof reasoningTrace?.reasoning === 'string' && reasoningTrace.reasoning.length > 0
      ? reasoningTrace.reasoning
      : undefined);

  // Support JSON-serialized trace objects arriving inside reasoning text
  if (
    effectiveReasoning &&
    (!effectiveTrace ||
      (!Array.isArray(effectiveTrace.tool_calls) && !Array.isArray(effectiveTrace.steps)))
  ) {
    const parsedFromReasoning = tryParseJsonRecord(effectiveReasoning);
    if (
      parsedFromReasoning &&
      (Array.isArray(parsedFromReasoning.tool_calls) ||
        Array.isArray(parsedFromReasoning.steps) ||
        Array.isArray(parsedFromReasoning.thoughts))
    ) {
      effectiveTrace = parsedFromReasoning as ReasoningTraceData;
      effectiveReasoning =
        typeof parsedFromReasoning.reasoning === 'string'
          ? parsedFromReasoning.reasoning
          : undefined;
    }
  }

  const thoughts: string[] = Array.isArray(effectiveTrace?.thoughts)
    ? effectiveTrace.thoughts.filter((t): t is string => typeof t === 'string' && t.trim().length > 0)
    : [];

  const toolCalls: NormalizedToolCall[] = [];

  if (Array.isArray(effectiveTrace?.tool_calls)) {
    effectiveTrace.tool_calls.forEach((tc, idx) => {
      const normalized = normalizeRawToolItem(tc, idx);
      if (normalized) {
        toolCalls.push(normalized);
      }
    });
  }

  if (Array.isArray(effectiveTrace?.steps)) {
    effectiveTrace.steps.forEach((step, idx) => {
      if (isRecord(step) && typeof step.thought === 'string' && step.thought.trim().length > 0) {
        if (!thoughts.includes(step.thought)) {
          thoughts.push(step.thought);
        }
      }
      if (!Array.isArray(effectiveTrace?.tool_calls) || effectiveTrace.tool_calls.length === 0) {
        const normalized = normalizeRawToolItem(step, idx);
        if (normalized) {
          toolCalls.push(normalized);
        }
      }
    });
  }

  // Support top-level or nested data_analyst sandbox execution payloads
  if (toolCalls.length === 0 && effectiveTrace) {
    const analystRecord = isRecord(effectiveTrace.data_analyst)
      ? effectiveTrace.data_analyst
      : typeof effectiveTrace.code === 'string' || typeof effectiveTrace.python_code === 'string'
        ? effectiveTrace
        : null;

    if (analystRecord) {
      const codeVal = analystRecord.code ?? analystRecord.python_code ?? analystRecord.script;
      if (typeof codeVal === 'string' && codeVal.trim().length > 0) {
        const execOut =
          analystRecord.execution ??
          analystRecord.sandbox_result ??
          analystRecord.output ??
          analystRecord.stdout ??
          null;
        toolCalls.push({
          id: 'run_python_analysis-0',
          tool: 'run_python_analysis',
          input: { code: codeVal },
          output:
            typeof execOut === 'string' || isRecord(execOut)
              ? execOut
              : execOut !== null
                ? JSON.stringify(execOut, null, 2)
                : null,
        });
      }
    }
  }

  return {
    rawReasoning: effectiveReasoning,
    thoughts,
    toolCalls,
  };
}

function copyTextSafely(text: string): void {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    void navigator.clipboard.writeText(text).catch(() => {});
  }
}

interface PythonSandboxStepCardProps {
  toolCall: NormalizedToolCall;
  callNumber: number;
  isStreaming: boolean;
}

function PythonSandboxStepCard({
  toolCall,
  callNumber,
  isStreaming,
}: PythonSandboxStepCardProps) {
  const [copiedCode, setCopiedCode] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const codeSnippet = extractPythonSnippet(toolCall.input);
  const observation = parseSandboxObservation(toolCall.output);
  const isBlocked = observation.status === 'blocked';

  const handleCopyCode = () => {
    copyTextSafely(codeSnippet);
    setCopiedCode(true);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = setTimeout(() => {
      setCopiedCode(false);
    }, 2000);
  };

  return (
    <div
      className={`rounded-xl border p-3 space-y-2.5 shadow-md transition-colors ${
        isBlocked
          ? 'border-amber-500/35 bg-gradient-to-b from-red-950/20 to-neutral-950/95'
          : 'border-emerald-500/20 bg-gradient-to-b from-neutral-950/95 to-black/90'
      }`}
    >
      {/* Sandbox Security Header */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold tracking-tight ${
              isBlocked
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
            }`}
          >
            <ShieldCheck
              className={`h-3 w-3 shrink-0 ${
                isBlocked ? 'text-amber-400' : 'text-emerald-400'
              }`}
            />
            <span>Sandboxed Python Execution · AST-Verified · 512 MiB Cap</span>
          </span>

          <span className="inline-flex items-center gap-1 font-mono text-[10px] text-neutral-400">
            <Terminal className="h-3 w-3 text-amber-400" />
            <span className="text-neutral-200">{toolCall.tool}</span>
          </span>
        </div>

        <span className="text-[10px] font-mono text-neutral-500">
          Call #{callNumber}
        </span>
      </div>

      {/* Executed Python Snippet Block */}
      <div className="rounded-lg border border-white/10 bg-[#07070b] overflow-hidden">
        <div className="flex items-center justify-between px-2.5 py-1.5 border-b border-white/5 bg-white/[0.02]">
          <span className="text-[10px] font-mono uppercase tracking-wider text-neutral-400">
            Python Snippet
          </span>
          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.04] hover:bg-white/[0.1] px-2 py-0.5 text-[10px] font-medium text-neutral-300 hover:text-white transition-colors"
            title="Copy executed Python code"
          >
            {copiedCode ? (
              <>
                <Check className="h-3 w-3 text-emerald-400" />
                <span className="text-emerald-400">Copied</span>
              </>
            ) : (
              <>
                <Copy className="h-3 w-3" />
                <span>Copy Code</span>
              </>
            )}
          </button>
        </div>

        <pre className="font-mono text-[11px] leading-relaxed text-neutral-200 p-3 overflow-x-auto whitespace-pre max-h-56">
          <code>{highlightPythonSnippet(codeSnippet)}</code>
        </pre>
      </div>

      {/* Sandbox Execution Output / AST Security Policy Rejection */}
      {observation.status === 'blocked' ? (
        <div className="rounded-lg border border-red-500/40 bg-gradient-to-r from-red-950/45 via-amber-950/30 to-red-950/25 p-2.5 space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/45 bg-red-500/20 px-2.5 py-0.5 text-[10px] font-bold tracking-wide text-amber-300">
              <ShieldAlert className="h-3.5 w-3.5 text-red-400 shrink-0" />
              <span>Blocked by AST Security Policy</span>
            </span>
            <span className="text-[10px] font-mono text-red-300/80">
              LocalPythonSandbox · Execution Halted
            </span>
          </div>
          <pre className="font-mono text-[11px] text-amber-200/95 whitespace-pre-wrap break-words leading-relaxed pl-0.5">
            {observation.errorMessage}
          </pre>
        </div>
      ) : observation.status === 'runtime_error' ? (
        <div className="rounded-lg border border-red-500/30 bg-red-950/25 p-2.5 space-y-1">
          <div className="flex items-center justify-between text-[10px]">
            <span className="uppercase font-bold tracking-wider text-red-300 flex items-center gap-1">
              <AlertTriangle className="h-3 w-3 text-red-400" />
              <span>Sandbox Runtime Error</span>
            </span>
            {observation.durationMs !== null && (
              <span className="font-mono text-neutral-500">
                {observation.durationMs.toFixed(1)} ms
              </span>
            )}
          </div>
          <pre className="font-mono text-[11px] text-red-200/90 whitespace-pre-wrap break-words max-h-40 overflow-x-auto">
            {observation.errorMessage}
          </pre>
        </div>
      ) : observation.status === 'success' ? (
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[10px]">
            <span className="uppercase font-bold tracking-wider text-emerald-400/90 flex items-center gap-1">
              <CheckCircle2 className="h-3 w-3" />
              <span>Computed Output (stdout)</span>
            </span>
            {observation.durationMs !== null && (
              <span className="font-mono text-neutral-500">
                {observation.durationMs.toFixed(1)} ms
              </span>
            )}
          </div>
          <pre className="font-mono text-[11px] leading-relaxed text-emerald-200 bg-emerald-950/20 p-2.5 rounded-lg overflow-x-auto whitespace-pre max-h-48 border border-emerald-500/20">
            {observation.stdout || '(Execution completed with no stdout output)'}
          </pre>
        </div>
      ) : isStreaming ? (
        <div className="text-[10px] font-mono text-amber-300/80 animate-pulse">
          Executing in isolated AST-verified sandbox…
        </div>
      ) : null}
    </div>
  );
}

export function AgentReasoningTrace({
  reasoning,
  reasoningTrace,
  defaultOpen = false,
  isStreaming = false,
}: AgentReasoningTraceProps) {
  const [isOpen, setIsOpen] = useState(defaultOpen || isStreaming);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const { rawReasoning, thoughts, toolCalls } = normalizeTracePayload(
    reasoning,
    reasoningTrace,
  );

  if (!rawReasoning && thoughts.length === 0 && toolCalls.length === 0) {
    return null;
  }

  const handleToggleOpen = () => {
    setIsOpen((prev) => !prev);
  };

  const handleCopy = () => {
    const textToCopy =
      rawReasoning ||
      JSON.stringify(
        {
          thoughts,
          toolCalls: toolCalls.map(({ tool, input, output }) => ({
            tool,
            input,
            output,
          })),
        },
        null,
        2,
      );
    copyTextSafely(textToCopy);
    setCopied(true);
    if (copyTimerRef.current) {
      clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = setTimeout(() => setCopied(false), 2000);
  };

  const stepCount =
    thoughts.length + toolCalls.length + (rawReasoning ? 1 : 0);

  return (
    <div className="my-2.5 rounded-xl border border-white/10 bg-black/40 overflow-hidden shadow-sm transition-all duration-200">
      {/* Accordion Header */}
      <button
        type="button"
        onClick={handleToggleOpen}
        className="w-full flex items-center justify-between px-3.5 py-2 text-left bg-white/[0.02] hover:bg-white/[0.05] transition-colors"
        aria-expanded={isOpen}
      >
        <div className="flex items-center gap-2 text-xs">
          <div className="flex h-5 w-5 items-center justify-center rounded-md bg-purple-500/15 text-purple-400">
            <Brain className="h-3 w-3" />
          </div>
          <span className="font-semibold text-neutral-300">
            Agent Reasoning & Tool Trace
          </span>
          <span className="text-[10px] font-mono rounded-full bg-white/10 px-1.5 py-0.2 text-neutral-400">
            {stepCount} step{stepCount !== 1 ? 's' : ''}
          </span>
          {isStreaming && (
            <span className="text-[10px] text-purple-400 animate-pulse font-mono flex items-center gap-1">
              • thinking…
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 text-neutral-400">
          {isOpen ? (
            <ChevronDown className="h-4 w-4" />
          ) : (
            <ChevronRight className="h-4 w-4" />
          )}
        </div>
      </button>

      {/* Accordion Body */}
      {isOpen && (
        <div className="px-4 py-3 border-t border-white/5 space-y-3 text-xs bg-black/60">
          <div className="flex justify-end">
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1 text-[11px] text-neutral-400 hover:text-white transition-colors"
              title="Copy reasoning trace"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-emerald-400" />
                  <span className="text-emerald-400">Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3" />
                  <span>Copy Trace</span>
                </>
              )}
            </button>
          </div>

          {/* Tool Invocations if any */}
          {toolCalls.length > 0 && (
            <div className="space-y-2.5">
              <span className="text-[10px] uppercase font-bold tracking-wider text-neutral-500">
                Executed Tools & Sandboxed Actions
              </span>
              {toolCalls.map((tc, idx) => {
                if (isPythonSandboxTool(tc.tool, tc.input)) {
                  return (
                    <PythonSandboxStepCard
                      key={tc.id}
                      toolCall={tc}
                      callNumber={idx + 1}
                      isStreaming={isStreaming}
                    />
                  );
                }

                const isSearch =
                  tc.tool.toLowerCase().includes('search') ||
                  tc.tool.toLowerCase().includes('retriev');

                const inputStr =
                  typeof tc.input === 'string'
                    ? tc.input
                    : JSON.stringify(tc.input, null, 2);

                const outputStr =
                  tc.output === undefined || tc.output === null
                    ? ''
                    : typeof tc.output === 'string'
                      ? tc.output
                      : JSON.stringify(tc.output, null, 2);

                return (
                  <div
                    key={tc.id}
                    className="rounded-lg border border-white/10 bg-neutral-950/80 p-2.5 space-y-1.5"
                  >
                    <div className="flex items-center justify-between text-[11px]">
                      <div className="flex items-center gap-1.5 font-mono font-medium">
                        {isSearch ? (
                          <Search className="h-3.5 w-3.5 text-blue-400" />
                        ) : (
                          <Code className="h-3.5 w-3.5 text-teal-400" />
                        )}
                        <span className="text-white">{tc.tool}</span>
                      </div>
                      <span className="text-[10px] text-neutral-500">
                        Call #{idx + 1}
                      </span>
                    </div>

                    {/* Tool Input */}
                    <pre className="font-mono text-[10px] text-neutral-300 bg-black/60 p-2 rounded overflow-x-auto whitespace-pre-wrap max-h-48 border border-white/5">
                      {inputStr}
                    </pre>

                    {/* Tool Observation */}
                    {outputStr && (
                      <div className="pt-1">
                        <span className="text-[9px] uppercase font-bold text-neutral-500">
                          Observation
                        </span>
                        <pre className="font-mono text-[10px] text-emerald-300/90 bg-emerald-950/20 p-2 rounded overflow-x-auto whitespace-pre-wrap max-h-36 border border-emerald-500/20">
                          {outputStr}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {/* Sequential Thoughts */}
          {thoughts.length > 0 && (
            <div className="space-y-1.5">
              <span className="text-[10px] uppercase font-bold tracking-wider text-neutral-500">
                Thought Process
              </span>
              <ul className="space-y-1.5 list-none pl-0">
                {thoughts.map((th, i) => {
                  const thoughtKey = `thought-${i}-${th.slice(0, 16)}`;
                  return (
                    <li
                      key={thoughtKey}
                      className="text-neutral-300 text-[11px] leading-relaxed pl-3 border-l-2 border-purple-500/40 italic"
                    >
                      {th}
                    </li>
                  );
                })}
              </ul>
            </div>
          )}

          {/* Raw Text Reasoning */}
          {rawReasoning && (
            <div className="space-y-1">
              <span className="text-[10px] uppercase font-bold tracking-wider text-neutral-500">
                Reasoning Trace
              </span>
              <div className="text-neutral-300 text-[11px] leading-relaxed whitespace-pre-wrap pl-3 border-l-2 border-neutral-700 font-mono bg-neutral-900/40 p-2 rounded">
                {rawReasoning}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
