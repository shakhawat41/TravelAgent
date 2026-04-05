import { useState, useCallback } from 'react';
import type { TravelRequest, DualPlanResponse, ResponseStatus } from '@/types/travel';
import { generatePlan } from '@/api/apiClient';

export interface PlanGenerationState {
  data: DualPlanResponse | null;
  loading: boolean;
  error: string | null;
  responseStatus: ResponseStatus | null;
}

export function usePlanGeneration() {
  const [state, setState] = useState<PlanGenerationState>({
    data: null,
    loading: false,
    error: null,
    responseStatus: null,
  });

  const generate = useCallback(async (req: TravelRequest) => {
    setState({ data: null, loading: true, error: null, responseStatus: null });
    try {
      const result = await generatePlan(req);
      setState({
        data: result,
        loading: false,
        error: null,
        responseStatus: result.status,
      });
      return result;
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unknown error';
      setState({ data: null, loading: false, error: message, responseStatus: null });
      return null;
    }
  }, []);

  const reset = useCallback(() => {
    setState({ data: null, loading: false, error: null, responseStatus: null });
  }, []);

  return { ...state, generate, reset };
}
