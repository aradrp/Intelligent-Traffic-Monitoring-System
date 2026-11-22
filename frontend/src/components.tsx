import type { ReactNode } from 'react'
import { ArrowUpRight, CarFront, ChartNoAxesCombined, CircleAlert, Film, Gauge, Inbox } from 'lucide-react'
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'
import type { Job, Result, Summary } from './api'

export const methods = { raw: 'Original', equalize: 'Histogram equalization', clahe: 'CLAHE', gamma: 'Gamma' }
export const count = (value?: number) => value === undefined ? '—' : value.toLocaleString()
export const pct = (value: number) => (value * 100).toFixed(1) + '%'
export const shortId = (id: string) => id.slice(0, 8)
export const label = (word: string) => word.charAt(0).toUpperCase() + word.slice(1)
export const directionLabel = (word: string) => word === 'negative_to_positive' ? 'Negative → Positive' : 'Positive → Negative'

export function Panel({ title, detail, action, children }: {
  title: string; detail?: string; action?: ReactNode; children: ReactNode
}) {
  return <section className="panel">
    <div className="panel-header"><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>{action}</div>
    {children}
  </section>
}

export function Empty({ title, detail, children }: { title: string; detail: string; children?: ReactNode }) {
  return <div className="empty"><span className="empty-icon"><Inbox size={22} /></span>
    <strong>{title}</strong><p>{detail}</p>{children}
  </div>
}

export function Notice({ text }: { text: string }) {
  return <div className="notice" role="alert"><CircleAlert size={18} />{text}</div>
}

export function KPIs({ summary }: { summary?: Summary }) {
  const fps = summary?.processing_seconds ? (summary.processed_frames / summary.processing_seconds).toFixed(1) : '—'
  const stats = [
    { key: 'Processed videos', value: count(summary?.processed_videos), icon: Film, sub: 'Unique source videos' },
    { key: 'Vehicle crossings', value: count(summary?.counted), icon: CarFront, sub: 'Across completed analyses' },
    { key: 'Completed analyses', value: count(summary?.completed_jobs), icon: ChartNoAxesCombined, sub: 'Jobs with published results' },
    { key: 'Processing throughput', value: fps, icon: Gauge, sub: 'Average frames per second' },
  ]
  return <div className="kpis">{stats.map(({ key, value, icon: Icon, sub }) =>
    <article className="metric" key={key}><div><span>{key}</span><Icon size={18} /></div>
      <strong>{value}</strong><p>{sub}</p>
    </article>)}</div>
}

export function JobsTable({ jobs, open }: { jobs: Job[]; open: (id: string) => void }) {
  if (!jobs.length) return <Empty title="No processing jobs yet" detail="Upload a road video to start an analysis." />
  return <div className="table-wrap"><table><thead>
    <tr><th>Job</th><th>Tracker</th><th>Enhancement</th><th>Status</th><th>Submitted</th><th><span className="sr-only">Open</span></th></tr>
  </thead><tbody>{jobs.map(job => <tr key={job.id}>
    <td className="mono">{shortId(job.id)}</td>
    <td>{job.config.tracker === 'botsort' ? 'BoT-SORT' : 'ByteTrack'}</td>
    <td>{methods[job.config.enhancement]}</td>
    <td><span className={'state ' + job.state}>{label(job.state)}</span></td>
    <td>{new Date(job.created_at).toLocaleString()}</td>
    <td><button className="icon-button" aria-label={'Open job ' + shortId(job.id)} onClick={() => open(job.id)}>
      <ArrowUpRight size={17} />
    </button></td>
  </tr>)}</tbody></table></div>
}

export function Trend({ series, variant = 'crossings' }: {
  series: Result['timeseries']; variant?: 'crossings' | 'occupancy_pct' | 'vehicles_in_roi' | 'crossings_per_min'
}) {
  if (!series.length) return <Empty title="No time series yet" detail="A completed job will populate this chart." />
  const name = { crossings: 'Crossings', occupancy_pct: 'Occupancy (%)',
    vehicles_in_roi: 'Vehicles in ROI', crossings_per_min: 'Crossings/min' }[variant]
  return <div className="chart" aria-label={name + ' over time'}>
    <ResponsiveContainer width="100%" height="100%"><AreaChart data={series} margin={{ right: 20, left: 0, top: 10 }}>
      <defs><linearGradient id={'fill-' + variant} x1="0" x2="0" y1="0" y2="1">
        <stop offset="5%" stopColor="#2d8b65" stopOpacity={0.36} /><stop offset="95%" stopColor="#2d8b65" stopOpacity={0.02} />
      </linearGradient></defs>
      <CartesianGrid vertical={false} stroke="#dae6de" strokeDasharray="4 5" />
      <XAxis dataKey="start_s" tickFormatter={value => value + 's'} tickLine={false} axisLine={false} />
      <YAxis tickLine={false} axisLine={false} domain={variant === 'occupancy_pct' ? [0, 100] : [0, 'auto']} />
      <Tooltip labelFormatter={value => 'Time ' + value + ' s'} />
      <Area dataKey={variant} name={name} fill={`url(#fill-${variant})`} stroke="#26835c"
        strokeWidth={2.25} dot type="monotone" isAnimationActive={false} />
    </AreaChart></ResponsiveContainer>
  </div>
}

export function Distribution({ data, directions = false }: { data?: Record<string, number>; directions?: boolean }) {
  if (!data || !Object.keys(data).length) {
    return <Empty title="No crossings recorded" detail="Counts appear after tracks cross the configured line." />
  }
  const rows = Object.entries(data).map(([category, value]) =>
    ({ category: directions ? directionLabel(category) : label(category), value }))
  return <div className="chart distribution"><ResponsiveContainer width="100%" height="100%">
    <BarChart data={rows} layout="vertical" margin={{ top: 10, right: 20, bottom: 8, left: 8 }}>
      <CartesianGrid horizontal={false} stroke="#dae6de" />
      <XAxis type="number" allowDecimals={false} axisLine={false} tickLine={false} />
      <YAxis dataKey="category" type="category" axisLine={false} tickLine={false} width={directions ? 150 : 90} />
      <Tooltip /><Bar name="Crossings" dataKey="value" fill="#357d61" radius={[0, 6, 6, 0]}
        barSize={19} isAnimationActive={false} />
    </BarChart>
  </ResponsiveContainer></div>
}
