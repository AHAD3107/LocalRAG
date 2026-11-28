import { useEffect, useMemo, useRef, useState } from 'react'
import { Activity, Cpu, HardDrive, MemoryStick, Monitor, RefreshCw } from 'lucide-react'
import { MainHeader } from '@/components/layout/MainHeader'
import { Button } from '@/components/ui/Button'
import { useSystemHardware, useSystemMetrics } from '@/features/system/hooks'
import { formatBytes, formatFrequency, formatPercent } from '@/features/system/format'
import { HardwareOverview } from '@/features/system/components/HardwareOverview'
import { MetricCard } from '@/features/system/components/MetricCard'
import { MetricChart, type ChartSample } from '@/features/system/components/MetricChart'
import { HardwareDetails } from '@/features/system/components/HardwareDetails'
import { appendHistory } from '@/features/system/history'

export function SystemMonitorPage() {
  const hardware = useSystemHardware()
  const [hardwareRefreshRequested, setHardwareRefreshRequested] = useState(false)
  const hardwareRefresh = useSystemHardware(true, hardwareRefreshRequested)
  const metrics = useSystemMetrics()
  const [cpuHistory, setCpuHistory] = useState<ChartSample[]>([])
  const [memoryHistory, setMemoryHistory] = useState<ChartSample[]>([])
  const [gpuHistory, setGpuHistory] = useState<ChartSample[]>([])
  const [vramHistory, setVramHistory] = useState<ChartSample[]>([])
  const lastTimestamp = useRef('')

  useEffect(() => {
    if (!metrics.data || metrics.data.timestamp === lastTimestamp.current) return
    lastTimestamp.current = metrics.data.timestamp
    const label = new Date(metrics.data.timestamp).toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
    const gpu = metrics.data.gpus[0]
    const vramPercent = gpu?.used_vram_bytes != null && gpu.total_vram_bytes
      ? gpu.used_vram_bytes / gpu.total_vram_bytes * 100
      : null

    setCpuHistory((value) =>
      appendHistory(value, metrics.data.cpu.utilization_percent == null ? null : {
        label,
        value: metrics.data.cpu.utilization_percent,
      }),
    )
    setMemoryHistory((value) => appendHistory(value, {
      label,
      value: metrics.data.memory.utilization_percent,
    }))
    setGpuHistory((value) => appendHistory(value, gpu?.utilization_percent == null ? null : {
      label,
      value: gpu.utilization_percent,
    }))
    setVramHistory((value) => appendHistory(value, vramPercent == null ? null : {
      label,
      value: vramPercent,
    }))
  }, [metrics.data])

  const activeHardware = hardwareRefreshRequested
    ? hardwareRefresh.data
    : hardware.data
  const activeHardwareLoading = hardwareRefreshRequested
    ? hardwareRefresh.isLoading
    : hardware.isLoading
  const activeHardwareError = hardwareRefreshRequested
    ? hardwareRefresh.error
    : hardware.error

  const gpu = metrics.data?.gpus[0]
  const storage = metrics.data?.disks ?? []
  const diskUsed = useMemo(
    () => storage.reduce((sum, disk) => sum + disk.used_bytes, 0),
    [storage],
  )
  const diskTotal = useMemo(
    () => storage.reduce((sum, disk) => sum + disk.total_bytes, 0),
    [storage],
  )

  async function refreshHardwareData() {
    setHardwareRefreshRequested(true)
    await hardwareRefresh.refetch()
  }

  return (
    <div className="flex h-full flex-col bg-[#F7F8FA]">
      <MainHeader
        title="System Monitor"
        subtitle="Live hardware telemetry from the LocalRAG backend"
        action={
          <Button variant="secondary" size="sm" onClick={() => metrics.refetch()} disabled={metrics.isFetching}>
            <RefreshCw size={15} className={metrics.isFetching ? 'animate-spin' : ''} />
            Refresh metrics
          </Button>
        }
      />

      <div className="flex-1 overflow-y-auto p-5">
        {activeHardwareLoading && (
          <div className="grid h-36 place-items-center rounded-xl border border-[#E2E6ED] bg-white text-sm text-[#94A3B8]">
            Detecting system hardware...
          </div>
        )}

        {activeHardwareError && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
            {activeHardwareError instanceof Error ? activeHardwareError.message : 'Hardware information is unavailable'}
          </div>
        )}

        {activeHardware && (
          <div className="mx-auto max-w-[1500px] space-y-5">
            <HardwareOverview
              hardware={activeHardware}
              onRefresh={refreshHardwareData}
              refreshing={hardwareRefresh.isFetching}
            />

            {metrics.isError && (
              <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-700">
                LocalRAG backend is unavailable. Live metrics could not be retrieved.
              </div>
            )}

            {metrics.data && (
              <>
                <section className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                  <MetricCard
                    title="CPU"
                    value={formatPercent(metrics.data.cpu.utilization_percent)}
                    detail={formatFrequency(metrics.data.cpu.frequency_mhz)}
                    icon={Cpu}
                    progress={metrics.data.cpu.utilization_percent}
                  />
                  <MetricCard
                    title="Memory"
                    value={formatPercent(metrics.data.memory.utilization_percent)}
                    detail={`${formatBytes(metrics.data.memory.used_bytes)} used / ${formatBytes(metrics.data.memory.available_bytes)} available`}
                    icon={MemoryStick}
                    progress={metrics.data.memory.utilization_percent}
                  />
                  <MetricCard
                    title="GPU"
                    value={formatPercent(gpu?.utilization_percent)}
                    detail={gpu?.model ?? activeHardware.gpu_provider.message}
                    icon={Monitor}
                    progress={gpu?.utilization_percent}
                  />
                  <MetricCard
                    title="Storage"
                    value={diskTotal === 0 ? 'Unavailable' : `${formatBytes(diskUsed)} used`}
                    detail={`${formatBytes(diskTotal)} total across ${storage.length} partition${storage.length === 1 ? '' : 's'}`}
                    icon={HardDrive}
                    progress={diskTotal === 0 ? null : diskUsed / diskTotal * 100}
                  />
                </section>

                <section className="grid gap-3 md:grid-cols-2">
                  <MetricChart title="CPU utilization" unit="%" data={cpuHistory} />
                  <MetricChart title="Memory utilization" unit="%" data={memoryHistory} />
                  <MetricChart title="GPU utilization" unit="%" data={gpuHistory} />
                  <MetricChart title="VRAM usage" unit="%" data={vramHistory} />
                </section>

                <section className="grid gap-3 lg:grid-cols-3">
                  <article className="rounded-xl border border-[#E2E6ED] bg-white p-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
                      <Activity size={16} className="text-[#3156A5]" />
                      LocalRAG runtime
                    </div>
                    <dl className="mt-4 space-y-3 text-xs">
                      <RuntimeDetail label="Backend" value={metrics.isError ? 'Disconnected' : 'Connected'} />
                      <RuntimeDetail label="PID" value={metrics.data.process.pid.toString()} />
                      <RuntimeDetail label="Process CPU" value={formatPercent(metrics.data.process.cpu_percent)} />
                      <RuntimeDetail label="Process RAM" value={formatBytes(metrics.data.process.memory_bytes)} />
                      <RuntimeDetail label="Python" value={activeHardware.operating_system.python_version} />
                    </dl>
                  </article>

                  {gpu && (
                    <article className="rounded-xl border border-[#E2E6ED] bg-white p-4 lg:col-span-2">
                      <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
                        <Monitor size={16} className="text-[#3156A5]" />
                        GPU telemetry
                      </div>
                      <dl className="mt-4 grid gap-3 text-xs sm:grid-cols-2">
                        <RuntimeDetail label="VRAM used" value={formatBytes(gpu.used_vram_bytes)} />
                        <RuntimeDetail label="VRAM free" value={formatBytes(gpu.free_vram_bytes)} />
                        <RuntimeDetail label="Memory utilization" value={formatPercent(gpu.memory_utilization_percent)} />
                        <RuntimeDetail label="Temperature" value={gpu.temperature_c == null ? 'Unavailable' : `${gpu.temperature_c.toFixed(0)} °C`} />
                        <RuntimeDetail label="Power" value={gpu.power_watts == null ? 'Unavailable' : `${gpu.power_watts.toFixed(1)} W`} />
                        <RuntimeDetail label="Driver" value={activeHardware.gpu_provider.driver_version ?? 'Unavailable'} />
                      </dl>
                    </article>
                  )}
                </section>

                <HardwareDetails hardware={activeHardware} />

                <p className="text-right text-xs text-[#94A3B8]">
                  Last reading: {new Date(metrics.data.timestamp).toLocaleString()}
                </p>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  )
}

function RuntimeDetail({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <dt className="text-[#94A3B8]">{label}</dt>
      <dd className="max-w-[65%] break-words text-right font-medium text-[#172033]">{value}</dd>
    </div>
  )
}
