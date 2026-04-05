interface Props {
  visible: boolean;
  message?: string;
}

export function LoadingOverlay({ visible, message = 'Generating your travel plans…' }: Props) {
  if (!visible) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40">
      <div className="rounded-lg bg-white px-8 py-6 shadow-xl text-center">
        <div className="mx-auto mb-4 h-10 w-10 animate-spin rounded-full border-4 border-blue-200 border-t-blue-600" />
        <p className="text-sm font-medium text-gray-700">{message}</p>
        <p className="mt-1 text-xs text-gray-500">This may take a minute</p>
      </div>
    </div>
  );
}
