import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

export type ChartSample = {
  label: string
  value: number
}

export function MetricChart({
  title,
  unit,
  data,
}: {
  title: string
  unit: string
  data: ChartSample[]
}) {
  return (
    <article className="min-w-0 rounded-xl border border-[#E2E6ED] bg-white p-4">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-[#172033]">{title}</h3>
        <span className="text-xs text-[#94A3B8]">Last 60 samples</span>
      </div>
      <div className="h-44">
        {data.length === 0 ? (
          <div className="flex h-full items-center justify-center text-xs text-[#94A3B8]">
            Waiting for live readings
          </div>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={data} margin={{ top: 4, right: 4, bottom: 0, left: -24 }}>
              <CartesianGrid stroke="#EDF0F4" vertical={false} />
              <XAxis
                dataKey="label"
                tick={{ fontSize: 10, fill: '#94A3B8' }}
                tickLine={false}
                axisLine={false}
                minTickGap={24}
              />
              <YAxis
                domain={[0, 100]}
                tick={{ fontSize: 10, fill: '#94A3B8' }}
                tickLine={false}
                axisLine={false}
                tickFormatter={(value) => `${value}${unit}`}
              />
              <Tooltip
                formatter={(value) => [`${Number(value).toFixed(1)}${unit}`, title]}
                labelFormatter={(_, payload) => payload[0]?.payload?.label ?? ''}
              />
              <Area
                type="monotone"
                dataKey="value"
                stroke="#3156A5"
                fill="#EEF3FC"
                strokeWidth={2}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>
    </article>
  )
}
