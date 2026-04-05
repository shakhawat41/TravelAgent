import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import type { DualPlanResponse } from '@/types/travel';
import { PlanComparisonView } from '@/components/PlanComparisonView';
import { ChatInterface } from '@/components/ChatInterface';
import { ExportPanel } from '@/components/ExportPanel';
import { Button } from '@/components/ui/Button';

export function PlanResultsPage() {
  const navigate = useNavigate();
  const [response, setResponse] = useState<DualPlanResponse | null>(null);

  useEffect(() => {
    const stored = sessionStorage.getItem('planResult');
    if (stored) {
      setResponse(JSON.parse(stored) as DualPlanResponse);
    }
  }, []);

  if (!response) {
    return (
      <div className="text-center py-12">
        <p className="text-gray-500 mb-4">No plan results found.</p>
        <Button onClick={() => navigate('/')}>Go Back</Button>
      </div>
    );
  }

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-bold text-gray-900">Your Travel Plans</h2>
        <div className="flex gap-3">
          <ExportPanel response={response} />
          <Button variant="secondary" onClick={() => navigate('/')}>
            New Plan
          </Button>
        </div>
      </div>

      <PlanComparisonView response={response} />

      <div className="max-w-2xl">
        <ChatInterface sessionId={response.request_id} />
      </div>
    </div>
  );
}
