import type { DaySchedule, ActivityEntry } from '@/types/travel';

interface Props {
  itinerary: DaySchedule[];
}

function ActivitySlot({ label, activity }: { label: string; activity: ActivityEntry }) {
  return (
    <div className="flex items-start gap-3 py-2">
      <span className="w-20 shrink-0 text-xs font-medium uppercase text-gray-500">{label}</span>
      <div className="text-sm">
        <p className="font-medium text-gray-800">{activity.name}</p>
        <p className="text-gray-500">
          ${activity.estimated_cost.toFixed(0)} · {activity.duration_hours}h
          {activity.travel_time_minutes > 0 && ` · ${activity.travel_time_minutes}min travel`}
        </p>
      </div>
    </div>
  );
}

export function ItineraryTimeline({ itinerary }: Props) {
  if (!itinerary.length) {
    return <p className="text-sm text-gray-500">No itinerary available.</p>;
  }

  return (
    <div className="space-y-4">
      {itinerary.map((day) => (
        <div key={day.day} className="rounded-md border border-gray-200 p-3">
          <div className="mb-2 flex items-center justify-between">
            <h4 className="text-sm font-semibold text-gray-800">
              Day {day.day} — {day.city}
            </h4>
            <span className="text-xs text-gray-500">{day.date}</span>
          </div>
          <div className="divide-y divide-gray-100">
            <ActivitySlot label="Morning" activity={day.morning} />
            <ActivitySlot label="Afternoon" activity={day.afternoon} />
            <ActivitySlot label="Evening" activity={day.evening} />
          </div>
          <p className="mt-2 text-xs text-gray-500">
            Daily food cost: ${day.food_cost.toFixed(0)}
          </p>
        </div>
      ))}
    </div>
  );
}
