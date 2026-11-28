import { describe, expect, it } from 'vitest'
import { formatBytes, formatFrequency, formatPercent } from './format'

describe('system metric formatting', () => {
  it('formats real byte values and unavailable values', () => {
    expect(formatBytes(1024)).toBe('1.0 KB')
    expect(formatBytes(null)).toBe('Unavailable')
  })

  it('formats percentages and frequencies', () => {
    expect(formatPercent(42.25)).toBe('42.3%')
    expect(formatPercent(null)).toBe('Unavailable')
    expect(formatFrequency(2400)).toBe('2400 MHz')
  })
})
