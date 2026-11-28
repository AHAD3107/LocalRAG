import { describe, expect, it } from 'vitest'
import { appendHistory, SAMPLE_LIMIT } from './history'
import type { ChartSample } from './components/MetricChart'

describe('appendHistory', () => {
  it('retains no more than 60 samples', () => {
    let history: ChartSample[] = []
    for (let index = 0; index < 75; index += 1) {
      history = appendHistory(history, {
        label: `sample-${index}`,
        value: index,
      })
    }

    expect(history).toHaveLength(SAMPLE_LIMIT)
    expect(history[0].label).toBe('sample-15')
    expect(history[59].label).toBe('sample-74')
  })

  it('does not add unavailable sensor readings', () => {
    const history = appendHistory([], null)
    expect(history).toEqual([])
  })
})
