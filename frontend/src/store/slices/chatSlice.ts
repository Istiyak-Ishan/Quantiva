import type { StateCreator } from 'zustand';
import type {
  ConversationItem,
  ConversationMessage,
  RetrievedChunk,
  StructuredCitation,
} from '@/lib/api';
import { type CitationSlice, mergeUniqueChunks } from './citationSlice';

export type ChatMode = 'direct' | 'agentic';

export interface ChatSlice {
  mode: ChatMode;
  conversations: ConversationItem[];
  activeConvId: string;
  loadingConversations: boolean;

  messages: ConversationMessage[];
  loadingMessages: boolean;
  isStreaming: boolean;
  currentStage: string | null;
  streamingAnswer: string;
  streamingReasoning: string;
  streamingSources: RetrievedChunk[];
  streamingCitations: StructuredCitation[];
  errorBanner: string | null;

  setMode: (mode: ChatMode) => void;
  setConversations: (conversations: ConversationItem[]) => void;
  prependConversation: (conversation: ConversationItem) => void;
  removeConversation: (convId: string) => void;
  setActiveConvId: (convId: string) => void;
  setLoadingConversations: (loading: boolean) => void;

  setMessages: (messages: ConversationMessage[]) => void;
  hydrateMessages: (messages: ConversationMessage[]) => void;
  appendMessage: (message: ConversationMessage) => void;
  setLoadingMessages: (loading: boolean) => void;
  setErrorBanner: (message: string | null) => void;

  startStream: (initialStage: string, optimisticUserMessage: ConversationMessage) => void;
  setCurrentStage: (stage: string | null) => void;
  appendStreamingAnswer: (token: string) => void;
  appendStreamingReasoning: (token: string) => void;
  mergeStreamingSources: (sources: RetrievedChunk[]) => void;
  setStreamingCitations: (citations: StructuredCitation[]) => void;
  finalizeStream: (convId: string, latencyMs?: number) => void;
  resetStream: () => void;
  startNewConversationState: (conversation: ConversationItem) => void;
}

const INITIAL_STREAM_STATE = {
  isStreaming: false,
  currentStage: null as string | null,
  streamingAnswer: '',
  streamingReasoning: '',
  streamingSources: [] as RetrievedChunk[],
  streamingCitations: [] as StructuredCitation[],
};

export const createChatSlice: StateCreator<
  ChatSlice & CitationSlice,
  [['zustand/devtools', never]],
  [],
  ChatSlice
> = (set) => ({
  mode: 'agentic',
  conversations: [],
  activeConvId: '',
  loadingConversations: true,

  messages: [],
  loadingMessages: false,
  ...INITIAL_STREAM_STATE,
  errorBanner: null,

  setMode: (mode) => set({ mode }, false, 'chat/setMode'),

  setConversations: (conversations) =>
    set({ conversations }, false, 'chat/setConversations'),

  prependConversation: (conversation) =>
    set(
      (state) => ({
        conversations: [
          conversation,
          ...state.conversations.filter((c) => c.id !== conversation.id),
        ],
      }),
      false,
      'chat/prependConversation',
    ),

  removeConversation: (convId) =>
    set(
      (state) => {
        const remaining = state.conversations.filter((c) => c.id !== convId);
        const removingActive = state.activeConvId === convId;
        return {
          conversations: remaining,
          activeConvId: removingActive ? (remaining[0]?.id ?? '') : state.activeConvId,
          messages: removingActive && remaining.length === 0 ? [] : state.messages,
        };
      },
      false,
      'chat/removeConversation',
    ),

  setActiveConvId: (convId) =>
    set({ activeConvId: convId }, false, 'chat/setActiveConvId'),

  setLoadingConversations: (loading) =>
    set({ loadingConversations: loading }, false, 'chat/setLoadingConversations'),

  setMessages: (messages) => set({ messages }, false, 'chat/setMessages'),

  hydrateMessages: (messages) =>
    set(
      (state) => {
        const lastAssistant = [...messages]
          .reverse()
          .find((m) => m.role === 'assistant' && (m.retrieved_chunks?.length ?? 0) > 0);
        return {
          messages,
          evidenceChunks: lastAssistant?.retrieved_chunks ?? state.evidenceChunks,
          evidenceCitations: lastAssistant?.citations ?? state.evidenceCitations,
        };
      },
      false,
      'chat/hydrateMessages',
    ),

  appendMessage: (message) =>
    set(
      (state) => ({ messages: [...state.messages, message] }),
      false,
      'chat/appendMessage',
    ),

  setLoadingMessages: (loading) =>
    set({ loadingMessages: loading }, false, 'chat/setLoadingMessages'),

  setErrorBanner: (message) =>
    set({ errorBanner: message }, false, 'chat/setErrorBanner'),

  startStream: (initialStage, optimisticUserMessage) =>
    set(
      (state) => ({
        ...INITIAL_STREAM_STATE,
        errorBanner: null,
        isStreaming: true,
        currentStage: initialStage,
        messages: [...state.messages, optimisticUserMessage],
      }),
      false,
      'chat/startStream',
    ),

  setCurrentStage: (stage) =>
    set({ currentStage: stage }, false, 'chat/setCurrentStage'),

  appendStreamingAnswer: (token) =>
    set(
      (state) => ({ streamingAnswer: state.streamingAnswer + token }),
      false,
      'chat/appendStreamingAnswer',
    ),

  appendStreamingReasoning: (token) =>
    set(
      (state) => ({ streamingReasoning: state.streamingReasoning + token }),
      false,
      'chat/appendStreamingReasoning',
    ),

  mergeStreamingSources: (sources) =>
    set(
      (state) => {
        const merged = mergeUniqueChunks(state.streamingSources, sources);
        return {
          streamingSources: merged,
          evidenceChunks: merged,
        };
      },
      false,
      'chat/mergeStreamingSources',
    ),

  setStreamingCitations: (citations) =>
    set(
      {
        streamingCitations: citations,
        evidenceCitations: citations,
      },
      false,
      'chat/setStreamingCitations',
    ),

  finalizeStream: (convId, latencyMs) =>
    set(
      (state) => {
        const finalAssistantTurn: ConversationMessage = {
          id: `asst-${Date.now()}`,
          conversation_id: convId,
          role: 'assistant',
          content: state.streamingAnswer,
          citations: state.streamingCitations,
          retrieved_chunks: state.streamingSources,
          reasoning_trace: state.streamingReasoning
            ? { reasoning: state.streamingReasoning }
            : null,
          latency_ms: latencyMs,
          created_at: new Date().toISOString(),
        };
        return {
          messages: [...state.messages, finalAssistantTurn],
          ...INITIAL_STREAM_STATE,
        };
      },
      false,
      'chat/finalizeStream',
    ),

  resetStream: () => set(INITIAL_STREAM_STATE, false, 'chat/resetStream'),

  startNewConversationState: (conversation) =>
    set(
      (state) => ({
        conversations: [
          conversation,
          ...state.conversations.filter((c) => c.id !== conversation.id),
        ],
        activeConvId: conversation.id,
        messages: [],
        evidenceChunks: [],
        evidenceCitations: [],
        activeCitationIndex: null,
      }),
      false,
      'chat/startNewConversationState',
    ),
});
