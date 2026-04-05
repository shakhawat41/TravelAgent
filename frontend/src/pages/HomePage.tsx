import { useNavigate } from 'react-router-dom';
import type { TravelRequest } from '@/types/travel';
import { usePlanGeneration } from '@/hooks/usePlanGeneration';
import { TravelRequestForm } from '@/components/TravelRequestForm';
import { LoadingOverlay } from '@/components/LoadingOverlay';

export function HomePage() {
  const navigate = useNavigate();
  const { loading, error, generate } = usePlanGeneration();

  async function handleSubmit(req: TravelRequest) {
    const result = await generate(req);
    if (result) {
      // Store result in sessionStorage so PlanResultsPage can read it
      sessionStorage.setItem('planResult', JSON.stringify(result));
      navigate('/results');
    }
  }

  return (
    <div>
      <LoadingOverlay visible={loading} />
      <div className="mb-6">
        <h2 className="text-xl font-bold text-gray-900">Plan Your Trip</h2>
        <p className="mt-1 text-sm text-gray-500">
          Fill in your travel details and we'll generate two optimized plans for you.
        </p>
      </div>
      {error && (
        <div className="mb-4 rounded-md bg-red-50 border border-red-200 p-4 text-sm text-red-700">
          {error}
        </div>
      )}
      <TravelRequestForm onSubmit={handleSubmit} loading={loading} />
    </div>
  );
}
