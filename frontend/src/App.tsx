import { useCallback, useEffect, useState } from 'react'
import { Activity, ArrowRight, BarChart3, FlaskConical, LayoutGrid, Plus, Route, ScanLine, Video } from 'lucide-react'
import { request, type Crossing, type Experiment, type Job, type Result, type Summary } from './api'
import Analysis from './Analysis'
import { Distribution, Empty, JobsTable, KPIs, Notice, Panel, Trend, count, directionLabel, label, shortId } from './components'
import { Evaluation, Experiments } from './Research'

const pages = [
  { id: 'overview', name: 'Overview', icon: LayoutGrid, detail: 'Vehicle counts, processing throughput and recent analyses.' },
  { id: 'analysis', name: 'Video Analysis', icon: Video, detail: 'Process uploaded traffic footage with configurable detection and tracking.' },
  { id: 'analytics', name: 'Traffic Analytics', icon: BarChart3, detail: 'Explore crossings, traffic flow and occupancy for a completed job.' },
  { id: 'evaluation', name: 'Model Evaluation', icon: ScanLine, detail: 'Compare performance on annotated day and night datasets.' },
  { id: 'experiments', name: 'Experiments', icon: FlaskConical, detail: 'Inspect the settings and provenance behind each measured run.' },
] as const

type Page = typeof pages[number]['id']
const currentPage = () => pages.find(page => '#' + page.id === window.location.hash)?.id ?? 'overview'

function Traffic({ jobs, selection, setSelection }: {
  jobs: Job[]; selection: string; setSelection: (id: string) => void
}) {
  const [result, setResult] = useState<Result>()
  const [crossings, setCrossings] = useState<Crossing[]>([])
  const [error, setError] = useState('')
  const [kind, setKind] = useState<'crossings' | 'crossings_per_min' | 'occupancy_pct' | 'vehicles_in_roi'>('crossings')
  const [category, setCategory] = useState('')
  const ready = jobs.filter(job => job.state === 'completed')
  const selected = ready.find(job => job.id === selection)?.id ?? ready[0]?.id
  useEffect(() => {
    setResult(undefined)
    setError('')
    setCategory('')
    if (!selected) return
    const controller = new AbortController()
    const opts = { signal: controller.signal }
    Promise.all([request<Result>(`/jobs/${selected}/results`, opts),
      request<Crossing[]>(`/analytics/crossings?job_id=${selected}&limit=1000`, opts)])
      .then(([data, events]) => { setResult(data); setCrossings(events) })
      .catch(e => { if (e.name !== 'AbortError') setError(e.message) })
    return () => controller.abort()
  }, [selected])
  if (!selected) return <Panel title="Completed jobs"><Empty title="No completed analyses"
    detail="Run a video analysis to unlock traffic trends." /></Panel>
  return <>
    <Panel title="Traffic timeline" detail="Elapsed video time. Occupancy measures the image-space ROI covered by vehicle boxes."
      action={<div className="actions">
        <select aria-label="Completed job" value={selected} onChange={e => setSelection(e.target.value)}>
          {ready.map(job => <option value={job.id} key={job.id}>{shortId(job.id)}</option>)}</select>
        <select aria-label="Traffic metric" value={kind} onChange={e => setKind(e.target.value as typeof kind)}>
          <option value="crossings">Crossings</option><option value="crossings_per_min">Crossings/min</option>
          <option value="occupancy_pct">Occupancy (%)</option><option value="vehicles_in_roi">Vehicles in ROI</option>
        </select>
      </div>}>
      {error && <Notice text={error} />}
      {result ? <Trend series={result.timeseries} variant={kind} /> : !error && <p role="status">Loading analytics…</p>}
    </Panel>
    {result && <>
      <div className="split">
        <Panel title="Vehicle categories" detail="Crossing events by vehicle category"><Distribution data={result.by_class} /></Panel>
        <Panel title="Direction counts" detail="Directions are relative to line endpoint order"><Distribution directions data={result.by_direction} /></Panel>
      </div>
      <Panel title="Crossing events" detail={count(result.counted) + ' total · shows the first 1,000 events'}
        action={<select aria-label="Vehicle class filter" value={category} onChange={e => setCategory(e.target.value)}>
          <option value="">All classes</option>{Object.keys(result.by_class).map(name => <option key={name}>{name}</option>)}
        </select>}>
        {crossings.length ? <div className="table-wrap"><table><thead>
          <tr><th>Time</th><th>Track</th><th>Class</th><th>Line</th><th>Direction</th></tr>
        </thead><tbody>{crossings.filter(event => !category || event.category === category).map(event =>
          <tr key={event.id + '/' + event.line + '/' + event.direction}><td>{event.timestamp.toFixed(2)} s</td>
            <td className="mono">#{event.id}</td><td>{label(event.category)}</td>
            <td>{event.line}</td><td>{directionLabel(event.direction)}</td></tr>)}</tbody></table></div> :
          <Empty title="No crossing events" detail="This job finished without a track crossing the configured line." />}
      </Panel>
    </>}
  </>
}

export default function App() {
  const [page, setPage] = useState<Page>(currentPage)
  const [jobs, setJobs] = useState<Job[]>([])
  const [summary, setSummary] = useState<Summary>()
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [active, setActive] = useState('')
  const [error, setError] = useState('')
  const [researchError, setResearchError] = useState('')
  const [researchLoading, setResearchLoading] = useState(true)
  const [loading, setLoading] = useState(true)
  const [recent, setRecent] = useState<Result>()
  const view = pages.find(item => item.id === page)!
  const recentId = jobs.find(job => job.state === 'completed')?.id

  const refresh = useCallback(async () => {
    try {
      const [queue, overview] = await Promise.all([request<Job[]>('/jobs?limit=50'), request<Summary>('/analytics/summary')])
      setJobs(queue)
      setSummary(overview)
      setError('')
    } catch (e) { setError(e instanceof Error ? e.message : 'Could not connect to the API') }
    finally { setLoading(false) }
  }, [])

  useEffect(() => {
    const handler = () => setPage(currentPage())
    window.addEventListener('hashchange', handler)
    void refresh()
    const timer = window.setInterval(() => { if (!document.hidden) void refresh() }, 2500)
    return () => { window.clearInterval(timer); window.removeEventListener('hashchange', handler) }
  }, [refresh])
  useEffect(() => {
    if (page !== 'evaluation' && page !== 'experiments') return
    const controller = new AbortController()
    setResearchLoading(true)
    request<Experiment[]>('/experiments', { signal: controller.signal }).then(data => {
      setExperiments(data); setResearchError(''); setResearchLoading(false)
    }).catch(e => { if (e.name !== 'AbortError') { setResearchError(e.message); setResearchLoading(false) } })
    return () => controller.abort()
  }, [page])
  useEffect(() => {
    setRecent(undefined)
    if (recentId) {
      const controller = new AbortController()
      request<Result>(`/jobs/${recentId}/results`, { signal: controller.signal }).then(setRecent).catch(() => undefined)
      return () => controller.abort()
    }
  }, [recentId])

  function go(next: Page) { window.location.hash = next; setPage(next) }
  function openJob(id: string) { setActive(id); if (id) go('analysis') }
  return <div className="shell">
    <a href="#content" className="skip" onClick={event => {
      event.preventDefault(); document.getElementById('content')?.focus()
    }}>Skip to content</a>
    <aside className="sidebar">
      <a className="brand" href="#overview" aria-label="TrafficScope overview">
        <span className="brand-mark"><Route size={24} strokeWidth={2.35} /></span>
        <span>TrafficScope<small>Traffic monitoring</small></span>
      </a>
      <nav aria-label="Workspace">{pages.map(({ id, name, icon: Icon }) =>
        <a key={id} href={'#' + id} aria-current={page === id ? 'page' : undefined} className={page === id ? 'selected' : ''}>
          <Icon size={19} strokeWidth={1.8} /><span>{name}</span>
        </a>)}</nav>
      <div className="sidebar-status" role="status"><Activity size={17} />
        <span><strong>{loading ? 'Connecting' : error ? 'API unavailable' : 'API connected'}</strong>
          <small>Local workspace</small></span><i className={error ? 'offline' : ''} /></div>
    </aside>
    <main id="content" className="main" tabIndex={-1}>
      <header className="page-header">
        <div><h1>{view.name}</h1><p>{view.detail}</p></div>
        {page !== 'analysis' && <button className="button primary" onClick={() => { setActive(''); go('analysis') }}>
          <Plus size={18} />New analysis</button>}
      </header>
      {error && <Notice text={error} />}
      {page === 'overview' && <>
        <KPIs summary={summary} />
        <div className="split overview-split">
          <Panel title="Traffic over time" detail="Crossings in the latest completed analysis"
            action={<button className="text-button" onClick={() => go('analytics')}>View analytics <ArrowRight size={15} /></button>}>
            <Trend series={recent?.timeseries ?? []} />
          </Panel>
          <Panel title="Vehicle distribution" detail="Crossings by class across completed jobs"><Distribution data={summary?.by_class} /></Panel>
        </div>
        <Panel title="Recent processing jobs" detail="Open a job to view its status and artifacts">
          {loading ? <p role="status">Loading processing jobs…</p> : <JobsTable jobs={jobs.slice(0, 8)} open={openJob} />}
        </Panel>
      </>}
      {page === 'analysis' && <Analysis jobs={jobs} active={jobs.find(job => job.id === active)} open={openJob} refresh={refresh} />}
      {page === 'analytics' && <Traffic jobs={jobs} selection={active} setSelection={setActive} />}
      {(page === 'evaluation' || page === 'experiments') && researchError && <Notice text={researchError} />}
      {page === 'evaluation' && (researchLoading ? <p role="status">Loading model evaluation…</p> : <Evaluation experiments={experiments} />)}
      {page === 'experiments' && <Experiments experiments={experiments} loading={researchLoading} />}
    </main>
  </div>
}
