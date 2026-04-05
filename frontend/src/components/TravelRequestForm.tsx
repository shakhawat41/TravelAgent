import { useState, type FormEvent } from 'react';
import type { TravelRequest, FoodPreference, TransportPreference } from '@/types/travel';
import { FormInput } from '@/components/ui/FormInput';
import { FormSelect } from '@/components/ui/FormSelect';
import { DatePicker } from '@/components/ui/DatePicker';
import { Button } from '@/components/ui/Button';

interface Props {
  onSubmit: (req: TravelRequest) => void;
  loading?: boolean;
}

interface FormErrors {
  budget?: string;
  adults?: string;
  origin_city?: string;
  destinations?: string;
  start_date?: string;
  end_date?: string;
}

export function TravelRequestForm({ onSubmit, loading }: Props) {
  const [budget, setBudget] = useState('');
  const [adults, setAdults] = useState('1');
  const [children, setChildren] = useState('0');
  const [originCity, setOriginCity] = useState('');
  const [originCountry, setOriginCountry] = useState('');
  const [destinations, setDestinations] = useState('');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [hotelClass, setHotelClass] = useState('');
  const [foodPref, setFoodPref] = useState('');
  const [interests, setInterests] = useState('');
  const [transportPref, setTransportPref] = useState('');
  const [errors, setErrors] = useState<FormErrors>({});

  function validate(): FormErrors {
    const e: FormErrors = {};
    if (!budget || Number(budget) <= 0) e.budget = 'Budget must be greater than 0';
    if (!adults || Number(adults) < 1) e.adults = 'At least 1 adult required';
    if (!originCity.trim()) e.origin_city = 'Origin city is required';
    if (!destinations.trim()) e.destinations = 'At least one destination required';
    if (!startDate) e.start_date = 'Start date is required';
    if (!endDate) e.end_date = 'End date is required';
    if (startDate && endDate && startDate >= endDate) e.end_date = 'End date must be after start date';
    return e;
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    const errs = validate();
    setErrors(errs);
    if (Object.keys(errs).length > 0) return;

    const req: TravelRequest = {
      budget: Number(budget),
      travelers: { adults: Number(adults), children: Number(children) },
      origin_city: originCity.trim(),
      origin_country: originCountry.trim() || undefined,
      destinations: destinations.split(',').map((d) => d.trim()).filter(Boolean),
      start_date: startDate,
      end_date: endDate,
      ...(hotelClass ? { hotel_class: Number(hotelClass) } : {}),
      ...(foodPref ? { food_preference: foodPref as FoodPreference } : {}),
      ...(interests.trim()
        ? { activity_interests: interests.split(',').map((i) => i.trim()).filter(Boolean) }
        : {}),
      ...(transportPref ? { transport_preference: transportPref as TransportPreference } : {}),
    };
    onSubmit(req);
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <FormInput
          label="Total Budget (USD)"
          type="number"
          min={1}
          value={budget}
          onChange={(e) => setBudget(e.target.value)}
          error={errors.budget}
        />
        <FormInput
          label="Adults"
          type="number"
          min={1}
          value={adults}
          onChange={(e) => setAdults(e.target.value)}
          error={errors.adults}
        />
        <FormInput
          label="Children"
          type="number"
          min={0}
          value={children}
          onChange={(e) => setChildren(e.target.value)}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <FormInput
          label="Origin City"
          placeholder="New York"
          value={originCity}
          onChange={(e) => setOriginCity(e.target.value)}
          error={errors.origin_city}
        />
        <FormInput
          label="Origin Country (optional)"
          placeholder="United States"
          value={originCountry}
          onChange={(e) => setOriginCountry(e.target.value)}
        />
      </div>

      <FormInput
        label="Destinations (comma-separated)"
        placeholder="Toronto, Dubai"
        value={destinations}
        onChange={(e) => setDestinations(e.target.value)}
        error={errors.destinations}
      />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <DatePicker
          label="Start Date"
          value={startDate}
          onChange={(e) => setStartDate(e.target.value)}
          error={errors.start_date}
        />
        <DatePicker
          label="End Date"
          value={endDate}
          onChange={(e) => setEndDate(e.target.value)}
          error={errors.end_date}
        />
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <FormSelect
          label="Hotel Class"
          value={hotelClass}
          onChange={(e) => setHotelClass(e.target.value)}
          options={[
            { value: '1', label: '1 Star' },
            { value: '2', label: '2 Stars' },
            { value: '3', label: '3 Stars' },
            { value: '4', label: '4 Stars' },
            { value: '5', label: '5 Stars' },
          ]}
        />
        <FormSelect
          label="Food Preference"
          value={foodPref}
          onChange={(e) => setFoodPref(e.target.value)}
          options={[
            { value: 'budget', label: 'Budget' },
            { value: 'moderate', label: 'Moderate' },
            { value: 'premium', label: 'Premium' },
          ]}
        />
        <FormSelect
          label="Transport Preference"
          value={transportPref}
          onChange={(e) => setTransportPref(e.target.value)}
          options={[
            { value: 'optimize_cost', label: 'Optimize Cost' },
            { value: 'optimize_comfort', label: 'Optimize Comfort' },
            { value: 'balanced', label: 'Balanced' },
          ]}
        />
      </div>

      <FormInput
        label="Activity Interests (comma-separated)"
        placeholder="history, nature, adventure"
        value={interests}
        onChange={(e) => setInterests(e.target.value)}
      />

      <Button type="submit" disabled={loading} className="w-full sm:w-auto">
        {loading ? 'Generating Plan…' : 'Generate Travel Plan'}
      </Button>
    </form>
  );
}
