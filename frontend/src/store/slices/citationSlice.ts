import type { StateCreator } from 'zustand';
import type { RetrievedChunk, StructuredCitation } from '@/lib/api';

export interface CitationSlice {
  evidenceOpen: boolean;
  evidenceChunks: RetrievedChunk[];
  evidenceCitations: StructuredCitation[];
  activeCitationIndex: number | null;

  setEvidenceOpen: (open: boolean) => void;
  toggleEvidence: () => void;
  setEvidence: (chunks: RetrievedChunk[], citations: StructuredCitation[]) => void;
  mergeEvidenceChunks: (chunks: RetrievedChunk[]) => void;
  setEvidenceCitations: (citations: StructuredCitation[]) => void;
  openCitation: (
    index: number,
    chunksOverride?: RetrievedChunk[],
    citationsOverride?: StructuredCitation[],
  ) => void;
  selectCitation: (index: number | null) => void;
  clearEvidence: () => void;
}

export function mergeUniqueChunks(
  existing: RetrievedChunk[],
  incoming: RetrievedChunk[],
): RetrievedChunk[] {
  const byId = new Map<string, RetrievedChunk>();
  for (const chunk of existing) {
    if (chunk.chunk_id) byId.set(chunk.chunk_id, chunk);
  }
  for (const chunk of incoming) {
    if (chunk.chunk_id) byId.set(chunk.chunk_id, chunk);
  }
  return Array.from(byId.values());
}

export const createCitationSlice: StateCreator<
  CitationSlice,
  [['zustand/devtools', never]],
  [],
  CitationSlice
> = (set) => ({
  evidenceOpen: false,
  evidenceChunks: [],
  evidenceCitations: [],
  activeCitationIndex: null,

  setEvidenceOpen: (open) =>
    set({ evidenceOpen: open }, false, 'citation/setEvidenceOpen'),

  toggleEvidence: () =>
    set(
      (state) => ({ evidenceOpen: !state.evidenceOpen }),
      false,
      'citation/toggleEvidence',
    ),

  setEvidence: (chunks, citations) =>
    set(
      { evidenceChunks: chunks, evidenceCitations: citations },
      false,
      'citation/setEvidence',
    ),

  mergeEvidenceChunks: (chunks) =>
    set(
      (state) => ({
        evidenceChunks: mergeUniqueChunks(state.evidenceChunks, chunks),
      }),
      false,
      'citation/mergeEvidenceChunks',
    ),

  setEvidenceCitations: (citations) =>
    set({ evidenceCitations: citations }, false, 'citation/setEvidenceCitations'),

  openCitation: (index, chunksOverride, citationsOverride) =>
    set(
      (state) => ({
        evidenceChunks: chunksOverride ?? state.evidenceChunks,
        evidenceCitations: citationsOverride ?? state.evidenceCitations,
        activeCitationIndex: index,
        evidenceOpen: true,
      }),
      false,
      'citation/openCitation',
    ),

  selectCitation: (index) =>
    set({ activeCitationIndex: index }, false, 'citation/selectCitation'),

  clearEvidence: () =>
    set(
      {
        evidenceChunks: [],
        evidenceCitations: [],
        activeCitationIndex: null,
      },
      false,
      'citation/clearEvidence',
    ),
});
