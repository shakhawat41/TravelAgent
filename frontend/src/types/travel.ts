/** TypeScript interfaces mirroring backend Pydantic models. */

// --- Enums ---

export type FoodPreference = 'budget' | 'moderate' | 'premium';
export type TransportPreference = 'optimize_cost' | 'optimize_comfort' | 'balanced';
export type ResponseStatus = 'success' | 'budget_infeasible' | 'partial';

// --- Request models ---

export interface TravelersInfo {
  adults: number;
  children: number;
}

export interface TravelRequest {
  budget: number;
  per_person_budget?: number;
  currency?: string;
  travelers: TravelersInfo;
  origin_city: string;
  origin_country?: string;
  destinations: string[];
  start_date: string; // ISO date
  end_date: string;
  hotel_class?: number;
  food_preference?: FoodPreference;
  activity_interests?: string[];
  transport_preference?: TransportPreference;
  visa_constraints?: string;
}

export interface QueryRequest {
  question: string;
  session_id?: string;
}

export interface QueryResponse {
  answer: string;
  sources: string[];
  confidence: number;
}

export interface FeedbackRequest {
  session_id: string;
  rating: number;
  comment?: string;
}

// --- Flight models ---

export interface RouteSegment {
  origin: string;
  destination: string;
  departure_date: string;
  return_date?: string;
}

export interface FlightOption {
  airline: string;
  departure_time: string;
  arrival_time: string;
  price: number;
  currency: string;
  stops: number;
  duration_minutes: number;
  booking_url?: string;
  data_source: string;
}

// --- Hotel models ---

export interface HotelOption {
  name: string;
  star_rating: number;
  price_per_night: number;
  total_cost: number;
  currency: string;
  location: string;
  amenities: string[];
  booking_url?: string;
  data_source: string;
}

// --- Transport models ---

export interface TransportOption {
  city: string;
  mode: string;
  estimated_daily_cost: number;
  total_cost: number;
  convenience_rating: number;
  airport_transfer_cost: number;
  currency: string;
  notes: string;
}

// --- Activity models ---

export interface ActivityEntry {
  name: string;
  estimated_cost: number;
  duration_hours: number;
  travel_time_minutes: number;
  category?: string;
  data_source: string;
}

export interface DaySchedule {
  day: number;
  city: string;
  date: string;
  morning: ActivityEntry;
  afternoon: ActivityEntry;
  evening: ActivityEntry;
  food_cost: number;
}

// --- Budget models ---

export interface MinimumCostBreakdown {
  flights: number;
  accommodation: number;
  transport: number;
  food: number;
}

export interface BudgetInfeasibilityReport {
  minimum_viable_cost: number;
  currency: string;
  minimum_breakdown: MinimumCostBreakdown;
  suggestions: string[];
  alternative_plan?: TravelPlan;
}

// --- Plan models ---

export interface CostBreakdown {
  flights: number;
  accommodation: number;
  transport: number;
  activities: number;
  food: number;
  miscellaneous: number;
}

export interface TravelPlan {
  plan_type: string;
  total_cost: number;
  currency: string;
  cost_breakdown: CostBreakdown;
  flight_details: FlightOption[];
  hotel_details: HotelOption[];
  transport_mode: string;
  transport_cost: number;
  itinerary: DaySchedule[];
  confidence_score: number;
  data_sources: string[];
}

export interface DualPlanResponse {
  status: ResponseStatus;
  cost_optimized?: TravelPlan;
  experience_optimized?: TravelPlan;
  infeasibility_report?: BudgetInfeasibilityReport;
  warnings: string[];
  request_id: string;
  generated_at: string;
}

// --- Health ---

export interface HealthResponse {
  status: string;
  services: Record<string, string>;
}
