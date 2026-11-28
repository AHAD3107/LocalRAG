export function formatBytes(bytes: number | null | undefined, decimals = 1) {
  if (bytes == null || bytes < 0) return 'Unavailable'
  if (bytes === 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  const unitIndex = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1)
  const value = bytes / 1024 ** unitIndex
  return `${value.toFixed(decimals)} ${units[unitIndex]}`
}

export function formatPercent(value: number | null | undefined) {
  return value == null ? 'Unavailable' : `${value.toFixed(1)}%`
}

export function formatFrequency(value: number | null | undefined) {
  return value == null ? 'Unavailable' : `${value.toFixed(0)} MHz`
}
