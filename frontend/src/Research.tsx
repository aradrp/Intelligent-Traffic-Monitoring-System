import { useState } from 'react'
import { FlaskConical, Moon, Sun } from 'lucide-react'
import type { Experiment } from './api'
import { Empty, Panel, label, methods, pct } from './components'

type Light = 'night' | 'daytime'
const methodName = (method: string) => methods[method as keyof typeof methods] ?? method

export function Evaluation({ experiments }: { experiments: Experiment[] }) {
  const [light, setLight] = useState<Light>('night')
  const detected = experiments.filter(experiment => experiment.kind === 'detection')
  const tracking = experiments.filter(experiment => experiment.kind === 'tracking')
  const fraction = (value: number | null) => value === null || value < 0 ? '—' : pct(value)
  const toggle = <div className="segmented" aria-label="Lighting">
    <button aria-pressed={light === 'night'} onClick={() => setLight('night')}><Moon size={15} />Night</button>
    <button aria-pressed={light === 'daytime'} onClick={() => setLight('daytime')}><Sun size={15} />Day</button>
  </div>
  return <>
    <Panel title="Detection accuracy" detail="Matched lighting subsets · COCO AP · precision and recall at the recorded threshold" action={toggle}>
      {detected.length === 0 && <Empty title="No detection experiments imported" detail="Measured runs appear when their results are available." />}
      {detected.map(experiment => {
        const rows = Object.entries(experiment.results[light] ?? {})
        return <div className="research-block" key={experiment.key}><h3>{experiment.name}</h3>
          {!rows.length ? <p className="muted">No measurements for this lighting subset.</p> : <>
            <p className="muted">{rows[0][1].images} held-out images</p>
            <div className="table-wrap"><table><thead><tr>
              <th>Preprocessing</th><th>mAP@50</th><th>mAP@50:95</th><th>Precision</th><th>Recall</th>
              <th>F1</th><th>Enhancement</th><th>Inference</th><th>Images/s</th>
            </tr></thead><tbody>{rows.map(([method, row]) => <tr key={method}>
              <th>{methodName(method)}</th><td>{fraction(row.map50)}</td><td><strong>{fraction(row.map5095)}</strong></td>
              <td>{pct(row.precision)}</td><td>{pct(row.recall)}</td><td>{pct(row.f1)}</td>
              <td>{row.enhance_ms.toFixed(2)} ms</td><td>{row.infer_ms.toFixed(2)} ms</td>
              <td>{row.image_pipeline_fps.toFixed(1)}</td>
            </tr>)}</tbody></table></div>
            <details><summary>Per-class AP, paired intervals and confusion matrices</summary>
              {rows.map(([method, row]) => <section className="matrix" key={method}>
                <h4>{methodName(method)}</h4>
                <p className="muted">{Object.entries(row.ap_by_class).map(([category, ap]) => label(category) + ' ' + fraction(ap)).join(' · ')}</p>
                {row.paired_f1_delta_ci95 && <p className="muted">Paired 95% CI for F1 change vs original
                  {' '}{row.paired_f1_delta_ci95.map(value => (value * 100).toFixed(2) + ' pp').join(' to ')}</p>}
                <div className="table-wrap"><table><thead><tr><th>True / predicted</th>
                  {experiment.labels.map(name => <th key={name}>{label(name)}</th>)}</tr></thead>
                  <tbody>{row.confusion.map((values, i) => <tr key={experiment.labels[i]}>
                    <th>{label(experiment.labels[i])}</th>
                    {values.map((value, j) => <td key={j} className={i === j ? 'matrix-match' : ''}>{value}</td>)}
                  </tr>)}</tbody></table></div>
              </section>)}
            </details>
          </>}
        </div>
      })}
    </Panel>
    <Panel title="Multi-object tracking" detail="Metrics measured against externally annotated track identities">
      {tracking.length === 0 && <Empty title="No tracking experiments imported" detail="Measured sequence comparisons appear when their results are available." />}
      {tracking.map(experiment => {
        const rows = experiment.results.filter(row => row.lighting === light && row.stride === 1)
        return <div className="research-block" key={experiment.key}>
          <h3>{experiment.name}</h3>
          {rows.length ? <div className="table-wrap"><table><thead><tr>
            <th>Sequence</th><th>Method</th><th>Tracker</th><th>HOTA</th><th>IDF1</th><th>MOTA</th><th>ID switches</th><th>FPS</th>
          </tr></thead><tbody>{rows.map(row => <tr key={row.sequence + row.method + row.tracker}>
            <td className="mono">{row.sequence}</td><td>{methodName(row.method)}</td>
            <td>{row.tracker === 'botsort' ? 'BoT-SORT' : 'ByteTrack'}</td>
            <td>{pct(row.hota)}</td><td>{pct(row.idf1)}</td><td>{pct(row.mota)}</td>
            <td>{row.id_switches}</td><td>{row.fps.toFixed(1)}</td>
          </tr>)}</tbody></table></div> : <p className="muted">No sequences measured for this lighting subset.</p>}
        </div>
      })}
    </Panel>
  </>
}

export function Experiments({ experiments, loading }: { experiments: Experiment[]; loading: boolean }) {
  return <Panel title="Experiment registry" detail="Run settings, hardware and recorded results">
    {loading ? <p role="status">Loading experiments…</p> : !experiments.length ?
      <Empty title="No recorded experiments" detail="Import completed research runs to view their settings and results." /> :
      <div className="experiment-list">{experiments.map(experiment =>
        <details key={experiment.key}><summary><FlaskConical size={17} /><strong>{experiment.name}</strong>
          <span className="state completed">{label(experiment.kind)}</span></summary>
          <p className="muted">Evidence SHA-256</p><code className="hash">{experiment.sha256}</code>
          <pre>{JSON.stringify({
            dataset_sha256: experiment.dataset_sha256, weights_sha256: experiment.weights_sha256,
            settings: experiment.settings, hardware: experiment.metadata, results: experiment.results,
          }, null, 2)}</pre>
        </details>)}</div>}
  </Panel>
}
