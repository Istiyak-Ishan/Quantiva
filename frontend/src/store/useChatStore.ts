import { create } from 'zustand';
import { devtools } from 'zustand/middleware';
import { type ChatSlice, createChatSlice } from './slices/chatSlice';
import { type CitationSlice, createCitationSlice } from './slices/citationSlice';

export type ChatStoreState = ChatSlice & CitationSlice;

export const useChatStore = create<ChatStoreState>()(
  devtools(
    (...args) => ({
      ...createCitationSlice(...args),
      ...createChatSlice(...args),
    }),
    { name: 'QuantivaChatStore' },
  ),
);

export type { ChatMode, ChatSlice } from './slices/chatSlice';
export type { CitationSlice } from './slices/citationSlice';
