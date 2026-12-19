export function Spinner({ className = '' }: { className?: string }) {
  return (
    <span
      className={`inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-500 border-t-transparent ${className}`}
      role="status"
      aria-label="Loading"
    />
  )
}
