import type { DualPlanResponse, TravelPlan } from '@/types/travel';
import { Button } from '@/components/ui/Button';

interface Props {
  response: DualPlanResponse;
}

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function planToCsvRows(plan: TravelPlan): string[][] {
  const rows: string[][] = [];
  rows.push(['Plan Type', plan.plan_type]);
  rows.push(['Total Cost', String(plan.total_cost)]);
  rows.push(['Confidence', String(plan.confidence_score)]);
  rows.push(['Transport Mode', plan.transport_mode]);
  rows.push([]);
  rows.push(['Category', 'Amount']);
  for (const [k, v] of Object.entries(plan.cost_breakdown)) {
    rows.push([k, String(v as number)]);
  }
  rows.push([]);
  rows.push(['Day', 'City', 'Morning', 'Afternoon', 'Evening', 'Food Cost']);
  for (const day of plan.itinerary) {
    rows.push([
      String(day.day),
      day.city,
      day.morning.name,
      day.afternoon.name,
      day.evening.name,
      String(day.food_cost),
    ]);
  }
  return rows;
}

function toCsv(rows: string[][]): string {
  return rows.map((r) => r.map((c) => `"${(c ?? '').replace(/"/g, '""')}"`).join(',')).join('\n');
}

export function ExportPanel({ response }: Props) {
  function exportJson() {
    downloadBlob(JSON.stringify(response, null, 2), 'travel-plan.json', 'application/json');
  }

  function exportCsv() {
    const sections: string[][] = [];
    if (response.cost_optimized) {
      sections.push(['=== Cost Optimized ===']);
      sections.push(...planToCsvRows(response.cost_optimized));
      sections.push([]);
    }
    if (response.experience_optimized) {
      sections.push(['=== Experience Optimized ===']);
      sections.push(...planToCsvRows(response.experience_optimized));
    }
    downloadBlob(toCsv(sections), 'travel-plan.csv', 'text/csv');
  }

  return (
    <div className="flex gap-3">
      <Button variant="secondary" onClick={exportJson}>
        Export JSON
      </Button>
      <Button variant="secondary" onClick={exportCsv}>
        Export CSV
      </Button>
    </div>
  );
}
