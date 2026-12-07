import { create } from 'zustand';
import { devtools } from 'zustand/middleware';

// ─── TYPES ───────────────────────────────────────────────────────────────────

export type DocumentStatus = 'pending' | 'uploading' | 'processing' | 'ready' | 'failed';

export interface Document {
  id: string;
  filename: string;
  status: DocumentStatus;
  uploadProgress: number;       // 0–100 (upload byte progress via XHR)
  chunkCount?: number | null;   // populated once indexing finishes
  failureReason?: string | null; // user-safe explanation for failed indexing
  addedAt: number;              // unix timestamp ms
}

// ─── STATE INTERFACE ──────────────────────────────────────────────────────────

interface DocumentState {
  documents: Document[];

  /** Set entire document list (e.g. hydrated from backend) */
  setDocuments: (docs: Document[]) => void;

  /** Fetch and hydrate documents from backend API */
  fetchDocuments: () => Promise<void>;

  /** Add a new document (skips duplicates by id). */
  addDocument: (doc: Omit<Document, 'addedAt'>) => void;

  /** Update status and/or upload progress for a specific document. */
  updateStatus: (
    id: string,
    status: DocumentStatus,
    progress?: number,
    chunkCount?: number | null,
    failureReason?: string | null,
  ) => void;

  /** Remove a document from local state (does NOT call the API). */
  removeDocument: (id: string) => void;

  /** Replace a temp id (from optimistic creation) with the real server id. */
  replaceId: (tempId: string, realId: string) => void;

  /** Derive selected doc ids for session creation (only 'ready' docs). */
  readyDocIds: () => string[];
}

// ─── STORE ───────────────────────────────────────────────────────────────────

export const useDocumentStore = create<DocumentState>()(
  devtools(
    (set, get) => ({
      documents: [],

      setDocuments: (docs) => set({ documents: docs }, false, 'setDocuments'),

      fetchDocuments: async () => {
        try {
          const { getDocuments, normalizeDocumentStatus } = await import('@/lib/api');
          const serverDocs = await getDocuments();
          const mappedDocs: Document[] = serverDocs.map((sd) => ({
            id: String(sd.id),
            filename: sd.filename,
            status: normalizeDocumentStatus(sd.status),
            uploadProgress: 100,
            chunkCount: sd.chunk_count,
            failureReason: sd.error_message ?? null,
            addedAt: new Date(sd.created_at).getTime() || Date.now(),
          }));
          set({ documents: mappedDocs }, false, 'fetchDocuments');
        } catch {
          // silently ignore if unauthenticated or network error
        }
      },

      addDocument: (doc) =>
        set(
          (state) => {
            if (state.documents.find((d) => d.id === doc.id)) return state;
            return {
              documents: [
                ...state.documents,
                { ...doc, addedAt: Date.now() },
              ],
            };
          },
          false,
          'addDocument',
        ),

      updateStatus: (id, status, progress, chunkCount, failureReason) =>
        set(
          (state) => ({
            documents: state.documents.map((doc) =>
              doc.id === id
                ? {
                    ...doc,
                    status,
                    uploadProgress: progress ?? doc.uploadProgress,
                    chunkCount: chunkCount !== undefined ? chunkCount : doc.chunkCount,
                    failureReason: failureReason !== undefined ? failureReason : doc.failureReason,
                  }
                : doc,
            ),
          }),
          false,
          'updateStatus',
        ),

      removeDocument: (id) =>
        set(
          (state) => ({
            documents: state.documents.filter((doc) => doc.id !== id),
          }),
          false,
          'removeDocument',
        ),

      replaceId: (tempId, realId) =>
        set(
          (state) => ({
            documents: state.documents.map((doc) =>
              doc.id === tempId ? { ...doc, id: realId } : doc,
            ),
          }),
          false,
          'replaceId',
        ),

      readyDocIds: () =>
        get()
          .documents.filter((d) => d.status === 'ready')
          .map((d) => d.id),
    }),
    { name: 'QuantivaDocumentStore' },
  ),
);
