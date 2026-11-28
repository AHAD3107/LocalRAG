import { useQuery } from '@tanstack/react-query'
import { getReadyStatus } from '@/lib/api-client'
import { cn } from '@/lib/utils'

export function ConnectionStatus({ compact = false }: { compact?: boolean }) {
  const query = useQuery({
    queryKey: ['ready'],
    queryFn: getReadyStatus,
    refetchInterval: 15_000,
  })

  const connected = query.isSuccess && query.data.status === 'ready'
  const label = query.isLoading
    ? 'Checking backend'
    : connected
      ? 'Backend ready'
      : 'Backend unavailable'

  return (
    <div
      className={cn(
        'flex items-center gap-2 text-xs',
        compact ? 'rounded-md px-2 py-1' : 'rounded-lg border border-[#E2E6ED] px-3 py-2',
      )}
      title={query.isError ? String(query.error) : undefined}
    >
      <span
        className={cn(
          'h-2 w-2 shrink-0 rounded-full',
          query.isLoading ? 'animate-pulse bg-[#94A3B8]' : connected ? 'bg-emerald-500' : 'bg-rose-500',
        )}
      />
      <span className="truncate text-[#64748B]">{label}</span>
    </div>
  )
}
