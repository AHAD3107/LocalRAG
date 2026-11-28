import type { ChartSample } from '@/features/system/components/MetricChart'

export const SAMPLE_LIMIT = 60

export function appendHistory(
  history: ChartSample[],
  sample: ChartSample | null,
): ChartSample[] {
  if (sample === null) return history
  return [...history, sample].slice(-SAMPLE_LIMIT)
}
