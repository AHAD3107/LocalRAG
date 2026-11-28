import { Cpu, HardDrive, Monitor, MemoryStick, RefreshCw } from 'lucide-react'
import type { HardwareInformation } from '@/lib/api-client'
import { formatBytes } from '@/features/system/format'
import { Button } from '@/components/ui/Button'

export function HardwareOverview({
  hardware,
  onRefresh,
  refreshing,
}: {
  hardware: HardwareInformation
  onRefresh: () => void
  refreshing: boolean
}) {
  const gpu = hardware.gpus[0]
  const diskCapacity = hardware.disks.reduce((sum, disk) => sum + disk.total_bytes, 0)

  const items = [
    {
      label: 'Processor',
      value: hardware.cpu.model,
      detail: `${hardware.cpu.physical_cores ?? 'Unavailable'} physical / ${hardware.cpu.logical_threads ?? 'Unavailable'} logical`,
      icon: Cpu,
    },
    {
      label: 'Memory',
      value: formatBytes(hardware.memory.total_bytes, 2),
      detail: 'Installed physical memory',
      icon: MemoryStick,
    },
    {
      label: 'Graphics',
      value: gpu?.model ?? 'No NVIDIA GPU detected',
      detail: gpu?.total_vram_gb != null ? `${gpu.total_vram_gb.toFixed(1)} GB VRAM` : hardware.gpu_provider.message,
      icon: Monitor,
    },
    {
      label: 'Storage',
      value: formatBytes(diskCapacity, 1),
      detail: `${hardware.disks.length} available partition${hardware.disks.length === 1 ? '' : 's'}`,
      icon: HardDrive,
    },
  ]

  return (
    <section>
      <div className="mb-3 flex items-center justify-between">
        <h2 className="text-sm font-semibold text-[#172033]">Hardware overview</h2>
        <Button variant="ghost" size="sm" onClick={onRefresh} disabled={refreshing}>
          <RefreshCw size={15} className={refreshing ? 'animate-spin' : ''} />
          Refresh hardware
        </Button>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {items.map((item) => (
          <article key={item.label} className="rounded-xl border border-[#E2E6ED] bg-white p-4">
            <div className="flex items-center gap-2 text-xs font-medium text-[#64748B]">
              <item.icon size={15} className="text-[#3156A5]" />
              {item.label}
            </div>
            <p className="mt-3 line-clamp-2 min-h-10 text-sm font-semibold leading-5 text-[#172033]">{item.value}</p>
            <p className="mt-1 text-xs text-[#94A3B8]">{item.detail}</p>
          </article>
        ))}
      </div>
    </section>
  )
}
