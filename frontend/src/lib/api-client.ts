import { z } from 'zod'

const healthSchema = z.object({ status: z.literal('ok') })

export const readySchema = z.object({
  status: z.enum(['ready', 'degraded']),
  ollama: z.boolean(),
  indexed_chunks: z.number().int().nonnegative(),
})

export const documentSchema = z.object({
  document_id: z.string(),
  filename: z.string(),
  chunks: z.number().int().nonnegative(),
})

export const gpuHardwareSchema = z.object({
  index: z.number().int().nonnegative(),
  model: z.string(),
  vendor: z.string(),
  total_vram_bytes: z.number().int().nonnegative().nullable().optional(),
  total_vram_gb: z.number().nonnegative().nullable().optional(),
  driver_version: z.string().nullable().optional(),
})

export const hardwareSchema = z.object({
  cpu: z.object({
    model: z.string(),
    physical_cores: z.number().int().nonnegative().nullable(),
    logical_threads: z.number().int().nonnegative().nullable(),
    base_frequency_mhz: z.number().nonnegative().nullable(),
    max_frequency_mhz: z.number().nonnegative().nullable(),
  }),
  memory: z.object({
    total_bytes: z.number().int().nonnegative(),
    total_gb: z.number().nonnegative(),
  }),
  gpus: z.array(gpuHardwareSchema),
  gpu_provider: z.object({
    name: z.literal('nvidia'),
    available: z.boolean(),
    message: z.string(),
    devices: z.array(gpuHardwareSchema),
    driver_version: z.string().nullable(),
  }),
  disks: z.array(z.object({
    device: z.string(),
    mountpoint: z.string(),
    filesystem_type: z.string(),
    total_bytes: z.number().int().nonnegative(),
    used_bytes: z.number().int().nonnegative(),
    free_bytes: z.number().int().nonnegative(),
    utilization_percent: z.number().nonnegative(),
  })),
  operating_system: z.object({
    name: z.string(),
    release: z.string(),
    version: z.string(),
    machine_architecture: z.string(),
    python_version: z.string(),
  }),
})

export const metricsSchema = z.object({
  timestamp: z.string(),
  cpu: z.object({
    utilization_percent: z.number().min(0).max(100).nullable(),
    frequency_mhz: z.number().nonnegative().nullable(),
    per_core_utilization: z.array(z.number().min(0).max(100)),
  }),
  memory: z.object({
    total_bytes: z.number().int().nonnegative(),
    used_bytes: z.number().int().nonnegative(),
    available_bytes: z.number().int().nonnegative(),
    utilization_percent: z.number().nonnegative(),
  }),
  gpus: z.array(z.object({
    index: z.number().int().nonnegative(),
    model: z.string(),
    utilization_percent: z.number().min(0).max(100).nullable(),
    memory_utilization_percent: z.number().min(0).max(100).nullable(),
    used_vram_bytes: z.number().int().nonnegative().nullable(),
    free_vram_bytes: z.number().int().nonnegative().nullable(),
    total_vram_bytes: z.number().int().nonnegative().nullable(),
    temperature_c: z.number().nullable(),
    power_watts: z.number().nonnegative().nullable(),
  })),
  disks: z.array(z.object({
    mountpoint: z.string(),
    total_bytes: z.number().int().nonnegative(),
    used_bytes: z.number().int().nonnegative(),
    free_bytes: z.number().int().nonnegative(),
    utilization_percent: z.number().nonnegative(),
  })),
  process: z.object({
    pid: z.number().int().positive(),
    cpu_percent: z.number().nonnegative(),
    memory_bytes: z.number().int().nonnegative(),
    memory_percent: z.number().nonnegative(),
  }),
})

export type ReadyStatus = z.infer<typeof readySchema>
export type DocumentRecord = z.infer<typeof documentSchema>
export type HardwareInformation = z.infer<typeof hardwareSchema>
export type SystemMetrics = z.infer<typeof metricsSchema>

async function getJson<T>(path: string, schema: z.ZodType<T>): Promise<T> {
  const response = await fetch(`/api${path}`, {
    headers: { Accept: 'application/json' },
  })

  if (!response.ok) {
    const detail = await response.text()
    throw new Error(detail || `Request failed with status ${response.status}`)
  }

  return schema.parse(await response.json())
}

export async function getHealth() {
  return getJson('/health', healthSchema)
}

export async function getReadyStatus() {
  return getJson('/ready', readySchema)
}

export async function getDocuments() {
  return getJson('/documents', z.array(documentSchema))
}

export async function getSystemHardware(refresh = false) {
  return getJson(
    `/system/hardware${refresh ? '?refresh=true' : ''}`,
    hardwareSchema,
  )
}

export async function getSystemMetrics() {
  return getJson('/system/metrics', metricsSchema)
}
