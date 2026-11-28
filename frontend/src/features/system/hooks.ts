import { useQuery } from '@tanstack/react-query'
import { getSystemHardware, getSystemMetrics } from '@/lib/api-client'

export function useSystemHardware(refresh = false, enabled = true) {
  return useQuery({
    queryKey: ['system-hardware', refresh],
    queryFn: () => getSystemHardware(refresh),
    enabled,
  })
}

export function useSystemMetrics() {
  return useQuery({
    queryKey: ['system-metrics'],
    queryFn: getSystemMetrics,
    refetchInterval: () =>
      typeof document !== 'undefined' && document.visibilityState === 'hidden'
        ? false
        : 2_000,
    refetchIntervalInBackground: false,
  })
}
