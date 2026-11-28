import { Cpu, HardDrive, Monitor, MemoryStick } from 'lucide-react'
import type { HardwareInformation } from '@/lib/api-client'
import { formatBytes } from '@/features/system/format'

export function HardwareDetails({ hardware }: { hardware: HardwareInformation }) {
  return (
    <section className="grid gap-3 lg:grid-cols-2">
      <article className="rounded-xl border border-[#E2E6ED] bg-white p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
          <Cpu size={16} className="text-[#3156A5]" />
          CPU
        </div>
        <dl className="mt-4 space-y-3 text-xs">
          <Detail label="Model" value={hardware.cpu.model} />
          <Detail label="Physical cores" value={hardware.cpu.physical_cores?.toString() ?? 'Unavailable'} />
          <Detail label="Logical threads" value={hardware.cpu.logical_threads?.toString() ?? 'Unavailable'} />
          <Detail label="Maximum frequency" value={hardware.cpu.max_frequency_mhz == null ? 'Unavailable' : `${hardware.cpu.max_frequency_mhz.toFixed(0)} MHz`} />
        </dl>
      </article>

      <article className="rounded-xl border border-[#E2E6ED] bg-white p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
          <MemoryStick size={16} className="text-[#3156A5]" />
          Memory
        </div>
        <dl className="mt-4 space-y-3 text-xs">
          <Detail label="Installed" value={formatBytes(hardware.memory.total_bytes, 2)} />
          <Detail label="OS" value={`${hardware.operating_system.name} ${hardware.operating_system.release}`} />
          <Detail label="Architecture" value={hardware.operating_system.machine_architecture} />
          <Detail label="Python" value={hardware.operating_system.python_version} />
        </dl>
      </article>

      <article className="rounded-xl border border-[#E2E6ED] bg-white p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
          <Monitor size={16} className="text-[#3156A5]" />
          NVIDIA devices
        </div>
        {hardware.gpus.length === 0 ? (
          <p className="mt-4 text-xs leading-5 text-[#64748B]">{hardware.gpu_provider.message}</p>
        ) : (
          <div className="mt-4 space-y-4">
            {hardware.gpus.map((gpu) => (
              <dl key={gpu.index} className="space-y-3 border-t border-[#E2E6ED] pt-3 text-xs first:border-0 first:pt-0">
                <Detail label={`GPU ${gpu.index}`} value={gpu.model} />
                <Detail label="Vendor" value={gpu.vendor} />
                <Detail label="VRAM" value={gpu.total_vram_gb == null ? 'Unavailable' : `${gpu.total_vram_gb.toFixed(2)} GB`} />
                <Detail label="Driver" value={gpu.driver_version ?? 'Unavailable'} />
              </dl>
            ))}
          </div>
        )}
      </article>

      <article className="rounded-xl border border-[#E2E6ED] bg-white p-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-[#172033]">
          <HardDrive size={16} className="text-[#3156A5]" />
          Storage partitions
        </div>
        {hardware.disks.length === 0 ? (
          <p className="mt-4 text-xs text-[#64748B]">No accessible partitions detected.</p>
        ) : (
          <dl className="mt-4 space-y-3 text-xs">
            {hardware.disks.map((disk) => (
              <div key={disk.mountpoint} className="border-t border-[#E2E6ED] pt-3 first:border-0 first:pt-0">
                <Detail label={disk.mountpoint} value={`${formatBytes(disk.free_bytes)} free / ${formatBytes(disk.total_bytes)} total`} />
              </div>
            ))}
          </dl>
        )}
      </article>
    </section>
  )
}

function Detail({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-start justify-between gap-4">
      <dt className="shrink-0 text-[#94A3B8]">{label}</dt>
      <dd className="max-w-[75%] break-words text-right font-medium text-[#172033]">{value}</dd>
    </div>
  )
}
