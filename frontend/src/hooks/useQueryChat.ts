import { useState, useCallback } from 'react';
import type { QueryResponse } from '@/types/travel';
import { queryChat } from '@/api/apiClient';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  sources?: string[];
}

export function useQueryChat(sessionId?: string) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const send = useCallback(
    async (question: string) => {
      setMessages((prev) => [...prev, { role: 'user', content: question }]);
      setLoading(true);
      setError(null);
      try {
        const res: QueryResponse = await queryChat({
          question,
          session_id: sessionId,
        });
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: res.answer, sources: res.sources },
        ]);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Unknown error';
        setError(msg);
        setMessages((prev) => [
          ...prev,
          { role: 'assistant', content: 'Sorry, something went wrong.' },
        ]);
      } finally {
        setLoading(false);
      }
    },
    [sessionId],
  );

  const clearChat = useCallback(() => {
    setMessages([]);
    setError(null);
  }, []);

  return { messages, loading, error, send, clearChat };
}
