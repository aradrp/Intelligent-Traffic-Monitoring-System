import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { Download, Film, Play, UploadCloud } from 'lucide-react'
import { artifactUrl, request, upload, type Config, type Job, type Model, type Point, type Result } from './api'
import { Empty, JobsTable, Notice, Panel, count, label, methods, shortId } from './components'

export const defaults: Config = {
  model: 'yolo11n', tracker: 'bytetrack', enhancement: 'raw', confidence: .25,
  imgsz: 640, batch: 1, frame_stride: 1, interval_seconds: 10, gamma: .6, clip_limit: 2,
  motion_compensation: false,
  lines: [{ name: 'main', start: [.1, .65], end: [.9, .65] }], roi: [.1, .35, .9, .95],
}

function Field({ title, children }: { title: string; children: ReactNode }) {
  return <label className="field"><span>{title}</span>{children}</label>
}

export default function Analysis({ jobs, active, open, refresh }: {
  jobs: Job[]; active?: Job; open: (id: string) => void; refresh: () => Promise<void>
}) {
  const [config, setConfig] = useState<Config>(defaults)
  const [models, setModels] = useState<Model[]>([])
  const [file, setFile] = useState<File>()
  const [url, setUrl] = useState('')
  const [uploaded, setUploaded] = useState<{ id: string; file: File }>()
  const [previewSize, setPreviewSize] = useState<Point>()
  const [pointIndex, setPointIndex] = useState(0)
  const [drawing, setDrawing] = useState(false)
  const [busy, setBusy] = useState(false)
  const [fraction, setFraction] = useState(0)
  const [error, setError] = useState('')
  const [result, setResult] = useState<Result>()
  const [resultError, setResultError] = useState('')
  const uploader = useRef<HTMLInputElement>(null)
  const activeId = active?.id
  const state = active?.state

  useEffect(() => { request<Model[]>('/models').then(setModels).catch(e => setError(e.message)) }, [])
  useEffect(() => {
    if (!file) { setUrl(''); return }
    setPreviewSize(undefined)
    const local = URL.createObjectURL(file)
    setUrl(local)
    return () => URL.revokeObjectURL(local)
  }, [file])
  useEffect(() => {
    setResult(undefined)
    setResultError('')
    if (activeId && state === 'completed') {
      const controller = new AbortController()
      request<Result>(`/jobs/${activeId}/results`, { signal: controller.signal }).then(setResult)
        .catch(e => { if (e.name !== 'AbortError') setResultError(e.message) })
      return () => controller.abort()
    }
  }, [activeId, state])

  function choose(input?: File) { setFile(input); setUploaded(undefined); setFraction(0); setError('') }
  function update<K extends keyof Config>(key: K, value: Config[K]) { setConfig(prev => ({ ...prev, [key]: value })) }
  function setPoint(index: number, value: Point) {
    setConfig(prev => ({ ...prev, lines: [{ ...prev.lines[0], [index === 0 ? 'start' : 'end']: value }] }))
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) { setError('Choose a video file first.'); return }
    setBusy(true)
    setError('')
    try {
      const asset = uploaded?.file === file ? uploaded : { ...await upload(file, setFraction), file }
      setUploaded(asset)
      const job = await request<Job>('/jobs', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ video_id: asset.id, config }),
      })
      open(job.id)
      await refresh()
    } catch (e) { setError(e instanceof Error ? e.message : 'Analysis could not be started') }
    finally { setBusy(false) }
  }

  async function remove() {
    if (!active || !window.confirm('Delete this source video and its analysis results?')) return
    try {
      await request<void>(`/videos/${active.video_id}`, { method: 'DELETE' })
      if (uploaded?.id === active.video_id) setUploaded(undefined)
      open('')
      await refresh()
    } catch (e) { setResultError(e instanceof Error ? e.message : 'Could not delete video') }
  }

  const { start, end } = config.lines[0]
  const numberField = (key: 'confidence' | 'imgsz' | 'batch' | 'frame_stride' | 'interval_seconds' | 'gamma' | 'clip_limit',
    name: string, min: number, max: number, step = 1) =>
    <Field title={name}><input type="number" min={min} max={max} step={step} required value={config[key]}
      onChange={e => update(key, e.target.valueAsNumber)} /></Field>
  return <>
    <div className="split analysis-split">
      <Panel title="Source video" detail="Select a traffic video and position the counting line.">
        <button type="button" className="dropzone" onClick={() => uploader.current?.click()}
          onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); choose(e.dataTransfer.files[0]) }}>
          <span className="empty-icon">{file ? <Film size={22} /> : <UploadCloud size={22} />}</span>
          <strong>{file?.name ?? 'Browse or drop a video'}</strong>
          <small>{file ? (file.size / 1024 / 1024).toFixed(1) + ' MB · Change video' : 'MP4, MOV, M4V, AVI, MKV or WebM'}</small>
        </button>
        <input type="file" accept=".mp4,.mov,.m4v,.avi,.mkv,.webm" ref={uploader} hidden
          aria-label="Source video" onChange={e => choose(e.target.files?.[0])} />
        {url && <div className="preview-section">
          <div className="preview" style={{ aspectRatio: previewSize ? previewSize.join(' / ') : '16 / 9' }}>
            <video src={url} controls={!drawing} muted preload="metadata" onLoadedMetadata={e =>
              setPreviewSize([e.currentTarget.videoWidth, e.currentTarget.videoHeight])} />
            <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
              <rect x={config.roi[0] * 1000} y={config.roi[1] * 1000}
                width={(config.roi[2] - config.roi[0]) * 1000} height={(config.roi[3] - config.roi[1]) * 1000}
                fill="none" stroke="#71d9bd" strokeWidth="1" vectorEffect="non-scaling-stroke" />
              <line x1={start[0] * 1000} y1={start[1] * 1000} x2={end[0] * 1000} y2={end[1] * 1000}
                stroke="#ffcb72" strokeWidth="2" vectorEffect="non-scaling-stroke" />
            </svg>
            {drawing && <button className="drawing-layer" aria-label="Place counting line point"
              onClick={e => {
                const r = e.currentTarget.getBoundingClientRect()
                setPoint(pointIndex, [Number(((e.clientX - r.left) / r.width).toFixed(3)),
                  Number(((e.clientY - r.top) / r.height).toFixed(3))])
                if (pointIndex === 0) setPointIndex(1)
                else setDrawing(false)
              }} />}
          </div>
          <button type="button" className="button secondary" onClick={() => { setDrawing(!drawing); setPointIndex(0) }}>
            {drawing ? 'Cancel line drawing' : 'Draw counting line'}
          </button>
          {drawing && <span className="muted" role="status"> Select the {pointIndex === 0 ? 'first' : 'second'} point.</span>}
        </div>}
      </Panel>
      <Panel title="Analysis settings" detail="Configure detection, tracking and aggregation.">
        <form onSubmit={submit} className="analysis-form">
          <Field title="Detection model"><select value={config.model} onChange={e => update('model', e.target.value)}>
            {models.length ? models.map(model => <option key={model.key} value={model.key} disabled={!model.available}>
              {model.name}{model.available ? '' : ' (unavailable)'}
            </option>) : <option value="yolo11n">YOLO11n</option>}
          </select></Field>
          <div className="field-grid">
            <Field title="Tracker"><select value={config.tracker} onChange={e => {
              const tracker = e.target.value as Config['tracker']
              setConfig(prev => ({ ...prev, tracker, motion_compensation: tracker === 'botsort' && prev.motion_compensation }))
            }}>
              <option value="bytetrack">ByteTrack</option><option value="botsort">BoT-SORT</option>
            </select></Field>
            <Field title="Enhancement"><select value={config.enhancement}
              onChange={e => update('enhancement', e.target.value as Config['enhancement'])}>
              {Object.entries(methods).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
            </select></Field>
          </div>
          <div className="field-grid">
            {numberField('confidence', 'Confidence threshold', .01, 1, .01)}
            {numberField('imgsz', 'Inference resolution', 160, 1280, 32)}
            {config.enhancement === 'gamma' && numberField('gamma', 'Gamma', .1, 5, .1)}
            {config.enhancement === 'clahe' && numberField('clip_limit', 'CLAHE clip limit', .1, 10, .1)}
          </div>
          {config.tracker === 'botsort' && <label className="check"><input type="checkbox" checked={config.motion_compensation}
            onChange={e => update('motion_compensation', e.target.checked)} />
            <span>Moving camera<small>Keeps vehicle IDs stable when the camera pans or shakes. Slower.</small></span></label>}
          <details><summary>Line, region and processing options</summary>
            <div className="field-grid">
              {numberField('frame_stride', 'Frame stride', 1, 10)}
              {numberField('batch', 'Inference batch size', 1, 16)}
              {numberField('interval_seconds', 'Aggregation interval (s)', 1, 3600)}
            </div>
            <div className="field-grid">
              {[start, end].flatMap((point, i) => point.map((value, j) => {
                const name = `${i === 0 ? 'Line start' : 'Line end'} ${j === 0 ? 'X' : 'Y'}`
                return <Field key={name} title={name}><input type="number" required min="0" max="1" step="0.001"
                  value={value} onChange={e => setPoint(i, j === 0 ? [e.target.valueAsNumber, point[1]]
                    : [point[0], e.target.valueAsNumber])} /></Field>
              }))}
              {config.roi.map((value, i) => <Field key={i} title={['ROI left', 'ROI top', 'ROI right', 'ROI bottom'][i]}>
                <input type="number" required min="0" max="1" step="0.001" value={value}
                  onChange={e => update('roi', config.roi.map((v, j) => i === j ? e.target.valueAsNumber : v) as Config['roi'])} />
              </Field>)}
            </div>
          </details>
          {error && <Notice text={error} />}
          <button className="button primary" disabled={busy} type="submit"><Play size={16} />
            {busy ? (fraction < 1 ? `Uploading ${Math.round(fraction * 100)}%` : 'Creating job…') : 'Start analysis'}
          </button>
        </form>
      </Panel>
    </div>
    {active && <Panel title={'Analysis ' + shortId(active.id)} action={<span className={'state ' + active.state}>{label(active.state)}</span>}>
      {(state === 'queued' || state === 'running') && <div className="progress-region" role="status">
        <progress max={1} value={active.progress} aria-label="Analysis progress" /><span>{Math.round(active.progress * 100)}%</span>
      </div>}
      {active.error && <Notice text={active.error} />}
      {resultError && <Notice text={resultError} />}
      {state === 'completed' && !result && !resultError && <p role="status">Loading analysis results…</p>}
      {result && <div className="result-block">
        <video src={artifactUrl(active.id, 'annotated.mp4')} controls preload="metadata" aria-label="Annotated video" />
        <div className="result-stats"><span><strong>{count(result.counted)}</strong> crossings</span>
          <span><strong>{count(result.tracked)}</strong> tracks</span>
          <span><strong>{result.processing_fps.toFixed(1)}</strong> processing FPS</span></div>
        <div className="actions">{result.artifacts.map(name => <a className={'button ' + (name === 'annotated.mp4' ? 'primary' : 'secondary')}
          key={name} href={artifactUrl(active.id, name, true)}><Download size={15} />{name}</a>)}</div>
      </div>}
      {(state === 'completed' || state === 'failed') && <button className="text-button danger" onClick={remove}>Delete source and results</button>}
    </Panel>}
    <Panel title="Processing queue">
      {jobs.length ? <JobsTable jobs={jobs} open={open} /> :
        <Empty title="Queue is empty" detail="A job appears here after you start an analysis." />}
    </Panel>
  </>
}
