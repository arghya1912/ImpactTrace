import type { Health, JobAccepted, JobStatus } from './types'

export class ApiError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// Vite proxies /api to FastAPI during local development.
async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`/api${path}`, {
    ...options,
    cache: 'no-store',
    credentials: 'same-origin',
    headers: {
      Accept: 'application/json',
      'X-ImpactTrace-Request': '1',
      ...(options?.body
        ? { 'Content-Type': 'application/json' }
        : {}),
    },
  })
  const data: unknown = await response.json().catch(() => null)

  if (!response.ok) {
    const detail = data && typeof data === 'object' && 'detail' in data
      ? data.detail : null
    throw new ApiError(response.status,
      typeof detail === 'string' ? detail : `Request failed (${response.status}).`)
  }
  if (data === null) {
    throw new Error('Expected a JSON response from ImpactTrace. Check the API proxy.')
  }
  return data as T
}

export function getHealth(signal?: AbortSignal) {
  return request<Health>('/health', { signal })
}

export function submitJob(question: string, threadId: string | null) {
  return request<JobAccepted>('/jobs', {
    method: 'POST',
    body: JSON.stringify({ question, thread_id: threadId }),
  })
}

export function getJob(jobId: string, signal?: AbortSignal) {
  return request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}`, { signal })
}
