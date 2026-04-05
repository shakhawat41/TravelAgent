import type {
  TravelRequest,
  DualPlanResponse,
  QueryRequest,
  QueryResponse,
  FeedbackRequest,
  HealthResponse,
} from '@/types/travel';

const API_BASE = import.meta.env.VITE_API_BASE ?? '';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export function generatePlan(req: TravelRequest): Promise<DualPlanResponse> {
  return request<DualPlanResponse>('/api/plan', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function queryChat(req: QueryRequest): Promise<QueryResponse> {
  return request<QueryResponse>('/api/query', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function submitFeedback(req: FeedbackRequest): Promise<{ message: string }> {
  return request<{ message: string }>('/api/feedback', {
    method: 'POST',
    body: JSON.stringify(req),
  });
}

export function checkHealth(): Promise<HealthResponse> {
  return request<HealthResponse>('/api/health');
}
