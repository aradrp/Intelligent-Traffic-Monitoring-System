export type State = 'queued' | 'running' | 'completed' | 'failed'
export type Tracker = 'bytetrack' | 'botsort'
export type Method = 'raw' | 'equalize' | 'clahe' | 'gamma'
export type Point = [number, number]

export interface Config {
  model: string
  tracker: Tracker
  enhancement: Method
  confidence: number
  imgsz: number
  frame_stride: number
  batch: number
  interval_seconds: number
  gamma: number
  clip_limit: number
  motion_compensation: boolean
  lines: { name: string; start: Point; end: Point }[]
  roi: [number, number, number, number]
}
export interface Job {
  id: string
  video_id: string
  model_key: string
  config: Config
  state: State
  progress: number
  error: string | null
  created_at: string
}
export interface Summary {
  processed_videos: number
  completed_jobs: number
  counted: number
  detections: number
  processed_frames: number
  processing_seconds: number
  by_class: Record<string, number>
  by_direction: Record<string, number>
}
export interface Result extends Omit<Summary, 'completed_jobs' | 'processed_videos'> {
  duration_s: number
  tracked: number
  processing_fps: number
  timeseries: { start_s: number; crossings: number; occupancy_pct: number; vehicles_in_roi: number;
    crossings_per_min: number }[]
  artifacts: string[]
}
export interface Model {
  key: string
  name: string
  available: boolean
}
export interface DetectionRow {
  map50: number
  map5095: number
  precision: number
  recall: number
  f1: number
  enhance_ms: number
  infer_ms: number
  image_pipeline_fps: number
  images: number
  ap_by_class: Record<string, number | null>
  confusion: number[][]
  paired_f1_delta_ci95?: [number, number]
}
export interface TrackRow {
  sequence: string
  lighting: string
  method: string
  tracker: string
  hota: number
  idf1: number
  mota: number
  id_switches: number
  fps: number
  stride: number
}
export interface Crossing {
  id: number
  category: string
  line: string
  direction: string
  timestamp: number
}
interface ExperimentBase {
  key: string
  name: string
  sha256: string
  settings?: Record<string, unknown>
  metadata?: Record<string, unknown>
  dataset_sha256?: string
  weights_sha256?: string
}
export type Experiment =
  | ExperimentBase & { kind: 'detection'; labels: string[]; results: Record<string, Record<string, DetectionRow>> }
  | ExperimentBase & { kind: 'tracking'; results: TrackRow[] }
  | ExperimentBase & { kind: 'training' | 'counting'; results?: unknown }

const root = '/api/v1'
export const artifactUrl = (id: string, name: string, download = false) =>
  `${root}/jobs/${id}/artifacts/${name}${download ? '?download=true' : ''}`

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(root + path, options)
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    const message = typeof error.detail === 'string' ? error.detail : `Request failed (${response.status})`
    throw new Error(message)
  }
  return (response.status === 204 ? undefined : await response.json()) as T
}

export function upload(file: File, progress: (fraction: number) => void): Promise<{ id: string }> {
  return new Promise((resolve, reject) => {
    const body = new FormData()
    body.append('file', file)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', root + '/videos/upload')
    xhr.responseType = 'json'
    xhr.upload.onprogress = event => { if (event.lengthComputable) progress(event.loaded / event.total) }
    xhr.onload = () => {
      if (xhr.status === 201) resolve(xhr.response)
      else reject(new Error(xhr.response?.detail ?? `Upload failed (${xhr.status})`))
    }
    xhr.onerror = () => reject(new Error('Upload failed. Check the API connection.'))
    xhr.send(body)
  })
}
