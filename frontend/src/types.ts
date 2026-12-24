export type Role = 'developer' | 'support' | 'guest'

export interface Health {
  status: string
  service: string
  role: Role
}

export interface Decision {
  route: string
  entity: string
  manifest: string
  max_hops: number
  clarification: string
  standalone_question: string
}

export interface DocumentEvidence {
  id: string
  kind: 'document'
  chunk_id: string
  source_url: string | null
  content: string
}

export interface GraphEvidence {
  id: string
  kind: 'graph'
  data: {
    relationship?: string
    service?: string
    target?: string
    path?: string[]
    hops?: number
    impact_type?: string
    rpc_method?: string
    topic?: string
    [key: string]: unknown
  }
}

export type Evidence = DocumentEvidence | GraphEvidence

export interface ChatResponse {
  thread_id: string
  role: Role
  decision: Decision
  answer: {
    claims: { text: string; evidence_ids: string[] }[]
    limitations: string[]
  }
  evidence: Evidence[]
  latency_seconds: number
}

export interface JobAccepted {
  job_id: string
  thread_id: string
  status: 'accepted'
}

export interface JobStatus {
  job_id: string
  thread_id: string
  status: 'queued' | 'running' | 'succeeded' | 'failed'
  completed_nodes: string[]
  elapsed_seconds: number
  result: ChatResponse | null
  error: { status_code: number; detail: string } | null
}
