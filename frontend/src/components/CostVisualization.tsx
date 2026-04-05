import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import type { CostBreakdown } from '@/types/travel';

interface Props {
  breakdown: CostBreakdown;
}

const COLORS = ['#3b82f6', '#10b981', '#f59e0b', '#8b5cf6', '#ef4444', '#6b7280'];

const LABELS: Record<keyof CostBreakdown, string> = {
  flights: 'Flights',
  accommodation: 'Accommodation',
  transport: 'Transport',
  activities: 'Activities',
  food: 'Food',
  miscellaneous: 'Misc',
};

export function CostVisualization({ breakdown }: Props) {
  const data = (Object.keys(LABELS) as (keyof CostBreakdown)[]).map((key, i) => ({
    name: LABELS[key],
    value: breakdown[key],
    fill: COLORS[i % COLORS.length],
  }));

  const total = data.reduce((s, d) => s + d.value, 0);

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between text-sm">
        <span className="text-gray-500">Total</span>
        <span className="font-semibold">${total.toLocaleString()}</span>
      </div>

      {/* Pie chart */}
      <ResponsiveContainer width="100%" height={220}>
        <PieChart>
          <Pie data={data} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={80} label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.fill} />
            ))}
          </Pie>
          <Tooltip formatter={(v: number) => `$${v.toLocaleString()}`} />
        </PieChart>
      </ResponsiveContainer>

      {/* Bar chart */}
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data}>
          <XAxis dataKey="name" tick={{ fontSize: 12 }} />
          <YAxis tick={{ fontSize: 12 }} />
          <Tooltip formatter={(v: number) => `$${v.toLocaleString()}`} />
          <Legend />
          <Bar dataKey="value" name="Cost (USD)">
            {data.map((d, i) => (
              <Cell key={i} fill={d.fill} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
