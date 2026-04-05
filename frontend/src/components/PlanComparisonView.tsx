import type { DualPlanResponse, TravelPlan, BudgetInfeasibilityReport, FlightOption, HotelOption } from '@/types/travel';
import { Card, CardHeader, CardBody } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { Tabs } from '@/components/ui/Tabs';
import { ItineraryTimeline } from '@/components/ItineraryTimeline';
import { CostVisualization } from '@/components/CostVisualization';

interface Props {
  response: DualPlanResponse;
}

function FlightDetails({ flights }: { flights: FlightOption[] }) {
  if (!flights.length) return <p className="text-sm text-gray-500">No flight details available.</p>;
  return (
    <div className="space-y-3">
      {flights.map((f, i) => (
        <div key={i} className="rounded-md border border-gray-200 p-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-gray-800">✈️ {f.airline}</span>
            <span className="font-semibold text-blue-600">${f.price.toLocaleString()}</span>
          </div>
          <div className="mt-1 grid grid-cols-2 gap-2 text-gray-600">
            <div>Departure: {new Date(f.departure_time).toLocaleString()}</div>
            <div>Arrival: {new Date(f.arrival_time).toLocaleString()}</div>
            <div>Stops: {f.stops === 0 ? 'Direct' : `${f.stops} stop${f.stops > 1 ? 's' : ''}`}</div>
            <div>Duration: {Math.floor(f.duration_minutes / 60)}h {f.duration_minutes % 60}m</div>
          </div>
          <Badge color={f.data_source === 'live' ? 'green' : 'gray'} className="mt-2">{f.data_source}</Badge>
        </div>
      ))}
    </div>
  );
}

function HotelDetails({ hotels }: { hotels: HotelOption[] }) {
  if (!hotels.length) return <p className="text-sm text-gray-500">No hotel details available.</p>;
  return (
    <div className="space-y-3">
      {hotels.map((h, i) => (
        <div key={i} className="rounded-md border border-gray-200 p-3 text-sm">
          <div className="flex items-center justify-between">
            <span className="font-semibold text-gray-800">🏨 {h.name}</span>
            <span className="font-semibold text-blue-600">${h.total_cost.toLocaleString()}</span>
          </div>
          <div className="mt-1 grid grid-cols-2 gap-2 text-gray-600">
            <div>Rating: {'⭐'.repeat(h.star_rating)}</div>
            <div>${h.price_per_night.toFixed(0)}/night</div>
            <div>Location: {h.location}</div>
            <div>
              {h.amenities.length > 0 && (
                <span>Amenities: {h.amenities.slice(0, 4).join(', ')}{h.amenities.length > 4 ? '…' : ''}</span>
              )}
            </div>
          </div>
          <Badge color={h.data_source === 'live' ? 'green' : 'gray'} className="mt-2">{h.data_source}</Badge>
        </div>
      ))}
    </div>
  );
}

function PlanCard({ plan }: { plan: TravelPlan }) {
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <h3 className="text-lg font-semibold capitalize">
            {plan.plan_type.replace('_', ' ')}
          </h3>
          <Badge color={plan.confidence_score >= 0.7 ? 'green' : 'yellow'}>
            {(plan.confidence_score * 100).toFixed(0)}% confidence
          </Badge>
        </div>
      </CardHeader>
      <CardBody>
        <div className="mb-4 grid grid-cols-2 gap-3 text-sm">
          <div>
            <span className="text-gray-500">Total Cost</span>
            <p className="font-semibold">${plan.total_cost.toLocaleString()}</p>
          </div>
          <div>
            <span className="text-gray-500">Transport</span>
            <p className="font-semibold capitalize">{plan.transport_mode}</p>
          </div>
          <div>
            <span className="text-gray-500">Data Sources</span>
            <div className="flex flex-wrap gap-1 mt-1">
              {plan.data_sources.map((s) => (
                <Badge key={s} color="blue">{s}</Badge>
              ))}
            </div>
          </div>
        </div>

        <Tabs
          tabs={[
            { key: 'cost', label: 'Cost Breakdown', content: <CostVisualization breakdown={plan.cost_breakdown} /> },
            { key: 'flights', label: 'Flights', content: <FlightDetails flights={plan.flight_details} /> },
            { key: 'hotels', label: 'Hotels', content: <HotelDetails hotels={plan.hotel_details} /> },
            { key: 'itinerary', label: 'Itinerary', content: <ItineraryTimeline itinerary={plan.itinerary} /> },
          ]}
        />
      </CardBody>
    </Card>
  );
}

function InfeasibilityPanel({ report }: { report: BudgetInfeasibilityReport }) {
  return (
    <div className="space-y-6">
      <Card className="border-red-200 bg-red-50">
        <CardBody>
          <h3 className="text-lg font-semibold text-red-800">Budget Insufficient</h3>
          <p className="mt-1 text-sm text-red-700">
            The minimum viable cost for this trip is{' '}
            <strong>${report.minimum_viable_cost.toLocaleString()} {report.currency}</strong>.
          </p>
          <div className="mt-3 grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
            {Object.entries(report.minimum_breakdown).map(([key, val]) => (
              <div key={key}>
                <span className="text-gray-500 capitalize">{key}</span>
                <p className="font-medium">${(val as number).toLocaleString()}</p>
              </div>
            ))}
          </div>
          <div className="mt-4">
            <h4 className="text-sm font-medium text-red-800">Suggestions</h4>
            <ul className="mt-1 list-disc pl-5 text-sm text-red-700">
              {report.suggestions.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </div>
        </CardBody>
      </Card>

      {report.alternative_plan && (
        <div>
          <h3 className="mb-3 text-lg font-semibold text-gray-800">
            Alternative 3-Day Budget Plan
          </h3>
          <PlanCard plan={report.alternative_plan} />
        </div>
      )}
    </div>
  );
}

export function PlanComparisonView({ response }: Props) {
  if (response.status === 'budget_infeasible' && response.infeasibility_report) {
    return <InfeasibilityPanel report={response.infeasibility_report} />;
  }

  return (
    <div className="space-y-4">
      {response.status === 'partial' && response.warnings.length > 0 && (
        <div className="rounded-md bg-yellow-50 border border-yellow-200 p-4">
          <h4 className="text-sm font-medium text-yellow-800">Warnings</h4>
          <ul className="mt-1 list-disc pl-5 text-sm text-yellow-700">
            {response.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {response.cost_optimized && <PlanCard plan={response.cost_optimized} />}
        {response.experience_optimized && <PlanCard plan={response.experience_optimized} />}
      </div>
    </div>
  );
}
