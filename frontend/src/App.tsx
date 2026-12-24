import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { ApiError, getHealth, getJob, submitJob } from './api'
import type { ChatResponse, Evidence, GraphEvidence, Health, JobStatus, Role } from './types'
import './App.css'

type Turn = {
  id: string
  question: string
  result: ChatResponse | null
  error: string | null
}

type Conversation = {
  id: string
  title: string
  threadId: string | null
  turns: Turn[]
}

type Pending = {
  jobId: string
  chatId: string
  question: string
}

type WorkspaceState = {
  chats: Conversation[]
  selectedId: string
  pending: Pending | null
}

const EXAMPLES = [
  { label: 'Impact analysis', question: 'What could be affected if the payment API changes?' },
  { label: 'RPC callers', question: 'Who calls PaymentService.Charge?' },
  { label: 'Event flow', question: 'Who produces and consumes the Kafka orders topic?' },
  { label: 'Documentation', question: 'How can checkout create a custom tracing span?' },
]
const MAX_CHATS = 20

function blankChat(): Conversation {
  return { id: crypto.randomUUID(), title: 'New conversation', threadId: null, turns: [] }
}

function freshWorkspace(): WorkspaceState {
  const chat = blankChat()
  return { chats: [chat], selectedId: chat.id, pending: null }
}

function storageKey(role: Role) {
  return `impacttrace.workspace.v1.${role}`
}

function loadWorkspace(role: Role): WorkspaceState {
  try {
    const raw = localStorage.getItem(storageKey(role))
    if (raw) {
      const saved = JSON.parse(raw) as WorkspaceState
      if (Array.isArray(saved.chats) && saved.chats.length > 0
        && saved.chats.every(chat => typeof chat.id === 'string' && Array.isArray(chat.turns))) {
        const selectedId = saved.chats.some(chat => chat.id === saved.selectedId)
          ? saved.selectedId : saved.chats[0].id
        const pending = saved.pending && saved.chats.some(chat => chat.id === saved.pending?.chatId)
          ? saved.pending : null
        return { ...saved, selectedId: pending?.chatId ?? selectedId, pending }
      }
    }
  } catch { /* A missing, disabled or damaged browser store must not prevent chat. */ }
  return freshWorkspace()
}

function duration(seconds: number) {
  if (seconds < 60) return `${seconds.toFixed(1)}s`
  const whole = Math.floor(seconds)
  return `${Math.floor(whole / 60)}m ${whole % 60}s`
}

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'An unexpected error occurred.'
}

function safeSource(url: string | null) {
  if (!url) return null
  try {
    const parsed = new URL(url)
    return parsed.protocol === 'https:' ? parsed.href : null
  } catch { return null }
}

function evidenceTitle(evidence: Evidence) {
  if (evidence.kind === 'document') {
    const firstLine = evidence.content.split('\n').find(line => line.startsWith('Section: '))
    return firstLine?.slice(9) || 'Documentation'
  }
  const data = evidence.data
  return data.path?.length ? data.path.join(' → ')
    : [data.service, data.rpc_method ?? data.topic ?? data.target].filter(Boolean).join(' → ')
      || data.relationship?.replaceAll('_', ' ') || 'Graph relationship'
}

function DependencyPaths({ evidence }: { evidence: Evidence[] }) {
  const paths = evidence.filter((item): item is GraphEvidence =>
    item.kind === 'graph' && Array.isArray(item.data.path) && item.data.path.length > 1)
  if (!paths.length) return null
  return (
    <section className="paths" aria-label="Retrieved dependency paths">
      <h4>Dependency paths</h4>
      {paths.map(({ id, data }) => (
        <div className="path-row" key={id}>
          <span className="path-type">{data.impact_type || 'dependency'}</span>
          <div className="path-nodes">
            {data.path?.map((name, index, all) => (
              <span className="path-step" key={`${index}-${name}`}>
                {index > 0 && <span className="path-arrow" aria-hidden="true">→</span>}
                <span className={`path-node ${index === all.length - 1 ? 'path-target' : ''}`}>{name}</span>
              </span>
            ))}
          </div>
          <span className="muted">{id}</span>
        </div>
      ))}
      <p className="path-note">Arrows follow configured dependencies, from the caller toward the target.</p>
    </section>
  )
}

function EvidenceCard({ item, turnId, cited }: { item: Evidence; turnId: string; cited: boolean }) {
  const url = item.kind === 'document' ? safeSource(item.source_url) : null
  return (
    <details className="evidence-card" id={`evidence-${turnId}-${item.id}`}>
      <summary>
        <span className={`evidence-id ${item.kind}`}>{item.id}</span>
        <span className="evidence-title">{evidenceTitle(item)}</span>
        <span className="evidence-mark">{cited ? 'Cited' : 'Retrieved'}</span>
      </summary>
      <div className="evidence-body">
        {item.kind === 'document' ? <>
          {url && <a href={url} target="_blank" rel="noopener noreferrer">Open pinned source ↗</a>}
          <pre>{item.content}</pre>
        </> : <pre>{JSON.stringify(item.data, null, 2)}</pre>}
      </div>
    </details>
  )
}

function Answer({ result, turnId }: { result: ChatResponse; turnId: string }) {
  const cited = new Set(result.answer.claims.flatMap(claim => claim.evidence_ids))
  const evidence = result.evidence
  function openCitation(id: string) {
    const target = document.getElementById(`evidence-${turnId}-${id}`)
    if (target instanceof HTMLDetailsElement) {
      target.open = true
      target.scrollIntoView({ behavior: 'smooth', block: 'center' })
      target.querySelector('summary')?.focus({ preventScroll: true })
    }
  }
  return (
    <article className="answer">
      <div className="answer-header">
        <span className="answer-name"><span className="mini-logo" aria-hidden="true">⌘</span> ImpactTrace</span>
        <span className="answer-meta">{result.decision.route.replaceAll('_', ' ')} · {duration(result.latency_seconds)}</span>
      </div>
      {result.decision.standalone_question && (
        <div className="resolved-question"><span>Resolved question</span>{result.decision.standalone_question}</div>
      )}
      <div className="claims">
        {result.answer.claims.map((claim, index) => (
          <p key={index}>{claim.text} {claim.evidence_ids.map(id => (
            <button key={id} className="citation" type="button" onClick={() => openCitation(id)}
              disabled={!evidence.some(item => item.id === id)} aria-label={`View evidence ${id}`}>{id}</button>
          ))}</p>
        ))}
      </div>
      {result.answer.limitations.length > 0 && <aside className="limitations">
        <strong>{result.decision.route === 'clarify' ? 'Clarification' : 'Limitations'}</strong>
        {result.answer.limitations.map((item, index) => <p key={index}>{item}</p>)}
      </aside>}
      <DependencyPaths evidence={evidence} />
      {evidence.length > 0 && <section className="sources">
        <h4>Evidence <span>{cited.size} cited · {evidence.length} retrieved</span></h4>
        {evidence.map(item => <EvidenceCard key={item.id} item={item} turnId={turnId} cited={cited.has(item.id)} />)}
      </section>}
    </article>
  )
}

function Question({ text }: { text: string }) {
  return <div className="question-row"><div className="question-bubble">{text}</div></div>
}

function Progress({ job, connection, submitting }: {
  job: JobStatus | null; connection: string; submitting: boolean
}) {
  const nodes = job?.completed_nodes ?? []
  let stage = 'Resolving question…'
  if (submitting) stage = 'Submitting request…'
  else if (!job || job.status === 'queued') stage = 'Waiting for worker…'
  else if (nodes.includes('record_turn')) stage = 'Finalizing response…'
  else if (nodes.includes('generate_answer') || nodes.includes('clarify')) stage = 'Saving conversation…'
  else if (nodes.some(node => node.startsWith('retrieve'))) stage = 'Generating grounded answer…'
  else if (nodes.includes('route')) stage = 'Retrieving evidence or preparing clarification…'
  return <section className="progress-panel" aria-live="polite">
    <div className="progress-head"><span className="spinner" aria-hidden="true" /><strong>{stage}</strong>
      {job && <span className="muted time">{duration(job.elapsed_seconds)}</span>}
    </div>
    {nodes.length > 0 && <ul className="completed-nodes">
      {nodes.map((node, index) => <li key={`${node}-${index}`}><span>✓</span> {node.replaceAll('_', ' ')}</li>)}
    </ul>}
    {connection && <p className="poll-warning">{connection}</p>}
  </section>
}

function Workspace({ role }: { role: Role }) {
  const [state, setState] = useState<WorkspaceState>(() => loadWorkspace(role))
  const [draft, setDraft] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [submittingQuestion, setSubmittingQuestion] = useState('')
  const [requestError, setRequestError] = useState('')
  const [progress, setProgress] = useState<JobStatus | null>(null)
  const [pollWarning, setPollWarning] = useState('')
  const submitGuard = useRef(false)
  const active = state.chats.find(chat => chat.id === state.selectedId) ?? state.chats[0]
  const pending = state.pending
  const busy = submitting || pending !== null
  const scroller = useRef<HTMLDivElement>(null)
  const SAMPLE_TRACE_URL = 'https://smith.langchain.com/public/2824f430-3a01-4789-8faa-59f10eb54b9b/r/01a2a71b-f274-768b-9179-16ada4b35c02?start_time=2026-12-24T08%3A12%3A36.34023Z'

  useEffect(() => {
    try { localStorage.setItem(storageKey(role), JSON.stringify(state)) }
    catch (error) { console.warn('ImpactTrace browser history could not be saved.', error) }
  }, [role, state])

  // Poll only one request at a time and abort the outstanding read on cleanup.
  // A transient GET failure never sends a second POST /jobs.
  useEffect(() => {
    if (!pending) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout> | undefined
    const controller = new AbortController()
    const current = pending

    function finish(result: ChatResponse | null, error: string | null) {
      if (stopped) return
      setState(previous => {
        if (previous.pending?.jobId !== current.jobId) return previous
        return {
          ...previous,
          pending: null,
          chats: previous.chats.map(chat => chat.id === current.chatId ? {
            ...chat,
            turns: [...chat.turns, { id: current.jobId, question: current.question, result, error }],
          } : chat),
        }
      })
      setProgress(null)
      setPollWarning('')
    }

    async function poll() {
      try {
        const job = await getJob(current.jobId, controller.signal)
        if (stopped) return
        setProgress(job)
        setPollWarning('')
        if (job.status === 'succeeded') {
          finish(job.result?.role === role ? job.result : null,
            job.result?.role === role ? null : 'The completed response is unavailable for this role.')
          return
        }
        if (job.status === 'failed') {
          finish(null, job.error?.detail ?? 'The workflow failed.')
          return
        }
        timer = setTimeout(poll, 2000)
      } catch (error) {
        if (stopped || controller.signal.aborted) return
        if (error instanceof ApiError && error.status >= 400 && error.status < 500) {
          finish(null, error.status === 404
            ? 'This job is no longer available. The backend may have restarted or removed its record.'
            : error.message)
          return
        }
        setPollWarning('Connection interrupted. Retrying status check in 5 seconds; the job has not been resubmitted.')
        timer = setTimeout(poll, 5000)
      }
    }
    void poll()
    return () => {
      stopped = true
      controller.abort()
      if (timer !== undefined) clearTimeout(timer)
    }
  }, [pending, role])

  useEffect(() => {
    const element = scroller.current

    if (!element) return

    const hasMessages =
      active.turns.length > 0 ||
      pending?.chatId === active.id ||
      Boolean(submittingQuestion)

    element.scrollTo({
      top: hasMessages ? element.scrollHeight : 0,
      behavior: hasMessages ? 'smooth' : 'auto'
    })
  }, [
    active.id,
    active.turns.length,
    pending?.jobId,
    submittingQuestion
  ])

  function newChat() {
    if (busy) return
    const chat = blankChat()
    setState(previous => ({ chats: [chat, ...previous.chats].slice(0, MAX_CHATS), selectedId: chat.id, pending: null }))
    setDraft('')
    setRequestError('')
  }

  async function send(question: string) {
    const text = question.trim()
    if (!text || text.length > 4000 || busy || submitGuard.current) return
    submitGuard.current = true
    setSubmitting(true)
    setSubmittingQuestion(text)
    setRequestError('')
    setProgress(null)
    setPollWarning('')
    setDraft(text)
    try {
      const health = await getHealth()
      if (health.status !== 'ready' || health.role !== role) {
        throw new Error('Backend status or role changed. Reload the page before submitting.')
      }
      const accepted = await submitJob(text, active.threadId)
      setState(previous => ({
        ...previous,
        selectedId: active.id,
        pending: { jobId: accepted.job_id, chatId: active.id, question: text },
        chats: previous.chats.map(chat => chat.id === active.id ? {
          ...chat,
          title: chat.turns.length ? chat.title : text,
          threadId: accepted.thread_id,
        } : chat),
      }))
      setDraft('')
    } catch (error) {
      setRequestError(`${errorMessage(error)} Your question was not automatically resubmitted.`)
    } finally {
      submitGuard.current = false
      setSubmitting(false)
      setSubmittingQuestion('')
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void send(draft)
  }

  const lastResult = [...active.turns].reverse().find(turn => turn.result)?.result
  const pendingText = pending?.chatId === active.id ? pending.question : submittingQuestion
  const examples = role === 'guest' ? EXAMPLES.filter(example => example.label === 'Documentation')
    : role === 'support' ? EXAMPLES.filter(example => ['Documentation', 'Impact analysis'].includes(example.label)) : EXAMPLES

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="logo-mark" aria-hidden="true"><span /><span /><span /></div><div><strong>ImpactTrace</strong><small>Codebase intelligence</small></div></div>
      <button className="new-chat" onClick={newChat} disabled={busy}><span aria-hidden="true">+</span> New conversation</button>
      <div className="sidebar-heading">Conversations</div>
      <nav className="conversation-list" aria-label="Conversation history">
        {state.chats.map(chat => <button className={`conversation ${chat.id === active.id ? 'selected' : ''}`}
          key={chat.id} disabled={busy} title={chat.title} onClick={() => {
            setState(previous => ({ ...previous, selectedId: chat.id }))
            setDraft(''); setRequestError('')
          }} aria-current={chat.id === active.id ? 'page' : undefined}>
          <span className="chat-glyph" aria-hidden="true">▤</span><span className="chat-title">{chat.title}</span>
        </button>)}
      </nav>
      <div className="sidebar-bottom"><div className="role-dot" /><div><small>Server role</small><strong>{role}</strong></div></div>
    </aside>
    <main className="main-panel">
      <header className="topbar">
        <div className="topbar-title"><span>Workspace</span><strong title={active.title}>{active.title}</strong></div>
        <div className="topbar-meta"><span className="status-dot" />{busy ? 'Workflow active' : 'Backend connected'}<span className="role-chip">{role}</span></div>
      </header>
      <aside className="demo-notice">
        <div className="demo-notice-row">
          <svg
            className="demo-notice-icon"
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
          >
            <circle cx="6" cy="6" r="2.5" />
            <circle cx="18" cy="6" r="2.5" />
            <circle cx="6" cy="18" r="2.5" />
            <path d="M6 8.5v7M18 8.5c0 6-12 4-12 7" />
          </svg>

          <div>
            <strong>Indexed codebase: OpenTelemetry Demo</strong>
            <p>
              ImpactTrace currently answers questions grounded in
              the OpenTelemetry Demo repository and its documentation.
            </p>
            <a
              href="https://github.com/open-telemetry/opentelemetry-demo"
              target="_blank"
              rel="noopener noreferrer"
            >
              Explore source repository ↗
            </a>
          </div>
        </div>

        <div className="demo-notice-divider" />

        <div className="demo-notice-row">
          <span className="demo-info-icon" aria-hidden="true">
            i
          </span>

          <div>
            <strong>Free-tier deployment</strong>
            <p>
              Hosted on Render's free tier. Initial loading and
              complex queries may take longer. Follow the workflow
              progress while your answer is prepared.
            </p>

            {SAMPLE_TRACE_URL && (
              <a
                href={SAMPLE_TRACE_URL}
                target="_blank"
                rel="noopener noreferrer"
              >
                View example LangSmith trace ↗
              </a>
            )}
          </div>
        </div>
      </aside>
      <div className="messages-scroll" ref={scroller}>
        <div className="message-column">
          {!active.turns.length && !pendingText && <section className="welcome">
            <div className="welcome-icon" aria-hidden="true"><i /><i /><i /><i /></div>
            <h1>Explore the OpenTelemetry Demo.</h1>
            <p>Ask about service dependencies, implementation details and change impact. Answers include the graph relationships and source documents used.</p>
            <h2 className="examples-heading">Try asking</h2>

            <div className="example-list">
              {examples.map(example => (
                <button
                  key={example.label}
                  type="button"
                  onClick={() => setDraft(example.question)}
                >
                  <span>{example.question}</span>
                  <span aria-hidden="true">↗</span>
                </button>
              ))}
            </div>
          </section>}
          {active.turns.map(turn => <div className="turn" key={turn.id}>
            <Question text={turn.question} />
            {turn.result && <Answer result={turn.result} turnId={turn.id} />}
            {turn.error && <aside className="error-panel" role="alert"><strong>Request did not complete</strong><p>{turn.error}</p><small>Check the backend before sending another request. A failed job may have left a partial checkpoint.</small></aside>}
          </div>)}
          {pendingText && <div className="turn">
            <Question text={pendingText} />
            <Progress job={progress} connection={pollWarning} submitting={submitting} />
          </div>}
        </div>
      </div>
      <div className="compose-area">
        <div className="composer-width">
          {requestError && <p className="request-error" role="alert">{requestError}</p>}
          <form className="composer" onSubmit={onSubmit}>
            <label className="visually-hidden" htmlFor="chat-question">Question about the codebase</label>
            <textarea id="chat-question" value={draft} onChange={event => setDraft(event.target.value)}
              maxLength={4000} rows={2} placeholder={busy ? 'Workflow is running…' : 'Ask a question about the codebase…'} disabled={busy}
              onKeyDown={event => {
                if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault()
                  event.currentTarget.form?.requestSubmit()
                }
              }} />
            <div className="composer-controls"><span>{draft.length > 0 ? `${draft.length}/4000` : 'Enter to send · Shift+Enter for a new line'}</span>
              <button className="send-button" type="submit" disabled={busy || !draft.trim()}>Send <span aria-hidden="true">↑</span></button>
            </div>
          </form>
          <div className="composer-footer"><span>{active.threadId ? `Thread ${active.threadId.slice(0, 8)}…` : 'New thread'}</span><span>{lastResult ? `Last response: ${duration(lastResult.latency_seconds)}` : 'Static evidence, not live runtime verification'}</span></div>
        </div>
      </div>
    </main>
  </div>
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    getHealth(controller.signal).then(result => {
      if (result.status !== 'ready' || !['developer', 'support', 'guest'].includes(result.role)) {
        throw new Error('ImpactTrace is not ready or returned an unknown role.')
      }
      if (!controller.signal.aborted) setHealth(result)
    }).catch(reason => { if (!controller.signal.aborted) setError(errorMessage(reason)) })
    return () => controller.abort()
  }, [attempt])

  if (health) return <Workspace key={health.role} role={health.role} />
  return <main className="connection-screen">
    <div className="connection-card">
      <div className="brand"><div className="logo-mark" aria-hidden="true"><span /><span /><span /></div><div><strong>ImpactTrace</strong><small>Codebase intelligence</small></div></div>
      {error ? <><h1>Backend unavailable</h1><p>{error}</p><p>Make sure FastAPI is running on port 8000 and the Vite proxy is configured.</p>
        <button className="send-button" onClick={() => { setError(''); setAttempt(value => value + 1) }}>Retry connection</button></>
        : <div className="progress-head"><span className="spinner" /> Connecting to ImpactTrace…</div>}
    </div>
  </main>
}
