import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import Analysis, { defaults } from './Analysis'
import { request, upload, type Job } from './api'

vi.mock('./api', async importOriginal => {
  const actual = await importOriginal<typeof import('./api')>()
  return { ...actual, request: vi.fn(), upload: vi.fn() }
})

const job: Job = {
  id: '12345678-0000-0000-0000-000000000001', video_id: 'source', model_key: 'yolo11n',
  config: defaults, state: 'queued', progress: 0, error: null, created_at: '2026-01-01T00:00:00Z',
}

beforeEach(() => {
  window.location.hash = ''
  vi.mocked(request).mockImplementation(async path => {
    if (path === '/jobs') return job
    if (path === '/analytics/summary') return { processed_videos: 0, counted: 0, completed_jobs: 0 }
    if (path === '/models') return [{ key: 'yolo11n', name: 'YOLO11n', available: true }]
    if (path.endsWith('/results')) return {
      counted: 2, tracked: 3, processing_fps: 9.3, artifacts: ['annotated.mp4', 'crossings.csv'],
    }
    return []
  })
  vi.stubGlobal('URL', class extends URL {
    static createObjectURL() { return 'blob:test' }
    static revokeObjectURL() {}
  })
})

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.resetAllMocks() })

describe('traffic workspace', () => {
  it('shows newly created workspaces without creating synthetic KPI values', async () => {
    render(<App />)
    expect(screen.getByRole('heading', { name: 'Overview' })).toBeTruthy()
    expect(await screen.findByText('API connected')).toBeTruthy()
    expect(await screen.findByText('No processing jobs yet')).toBeTruthy()
    await userEvent.click(screen.getByRole('button', { name: 'New analysis' }))
    expect(await screen.findByRole('heading', { name: 'Video Analysis' })).toBeTruthy()
  })

  it('requires a file and sends the selected tracking configuration on submission', async () => {
    const open = vi.fn()
    vi.mocked(upload).mockResolvedValue({ id: 'source' })
    render(<Analysis jobs={[]} open={open} refresh={async () => undefined} />)
    await userEvent.click(screen.getByRole('button', { name: 'Start analysis' }))
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Choose a video file first.')
    await userEvent.upload(screen.getByLabelText('Source video', { selector: 'input' }),
      new File(['test'], 'video.mp4', { type: 'video/mp4' }))
    await userEvent.selectOptions(screen.getByLabelText('Tracker'), 'botsort')
    await userEvent.click(screen.getByRole('button', { name: 'Start analysis' }))
    await waitFor(() => expect(open).toHaveBeenCalledWith(job.id))
    const call = vi.mocked(request).mock.calls.find(([path]) => path === '/jobs')
    expect(JSON.parse(String(call?.[1]?.body)).config.tracker).toBe('botsort')
  })

  it('offers motion compensation only with BoT-SORT and clears it for ByteTrack', async () => {
    vi.mocked(upload).mockResolvedValue({ id: 'source' })
    render(<Analysis jobs={[]} open={vi.fn()} refresh={async () => undefined} />)
    await userEvent.upload(screen.getByLabelText('Source video', { selector: 'input' }),
      new File(['test'], 'video.mp4', { type: 'video/mp4' }))
    expect(screen.queryByRole('checkbox')).toBeNull()
    await userEvent.selectOptions(screen.getByLabelText('Tracker'), 'botsort')
    await userEvent.click(screen.getByRole('checkbox', { name: /Moving camera/ }))
    const submitted = async () => {
      vi.mocked(request).mockClear()
      await userEvent.click(screen.getByRole('button', { name: 'Start analysis' }))
      await waitFor(() => expect(vi.mocked(request).mock.calls.some(([path]) => path === '/jobs')).toBe(true))
      const call = vi.mocked(request).mock.calls.find(([path]) => path === '/jobs')
      return JSON.parse(String(call?.[1]?.body)).config.motion_compensation
    }
    expect(await submitted()).toBe(true)
    await userEvent.selectOptions(screen.getByLabelText('Tracker'), 'bytetrack')
    expect(await submitted()).toBe(false)
  })

  it('loads completed results and links to downloads', async () => {
    render(<Analysis jobs={[]} active={{ ...job, state: 'completed', progress: 1 }}
      open={vi.fn()} refresh={async () => undefined} />)
    const download = await screen.findByRole('link', { name: 'annotated.mp4' })
    expect(download.getAttribute('href')).toContain('/artifacts/annotated.mp4?download=true')
  })

  it('reports API failures', async () => {
    vi.mocked(request).mockRejectedValue(new Error('Database is unavailable'))
    render(<App />)
    expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'Database is unavailable')
  })
})
