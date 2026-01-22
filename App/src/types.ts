// src/types.ts


export interface InferenceResponse {
  job_id?: string;
  status?: string;
  output?: string;
  message?: string;
}

// --- TYPES ---
export type RequestStatus = 'processing' | 'completed' | 'error';

export interface RequestItem {
  id: string;
  title: string;
  text: string;
  status: RequestStatus;
  result: string | null;
  timestamp: string;
}

export type ServerStatus = 'stopped' | 'starting' | 'running' | 'stopping';