export function SimBadge({ simulated, small = false }: { simulated: boolean; small?: boolean }) {
  if (!simulated) return null
  return (
    <span className={`badge badge-sim ${small ? 'px-1 py-0' : ''}`} title="No language model was executed for this response">
      simulation
    </span>
  )
}

export function StatusDot({ status }: { status: string }) {
  const color =
    status === 'healthy'
      ? 'bg-mint'
      : status === 'degraded'
        ? 'bg-amber'
        : 'bg-rose'
  return (
    <span className="relative flex h-2 w-2">
      {status === 'healthy' && (
        <span className={`absolute inline-flex h-full w-full rounded-full ${color} opacity-40 pulse-dot`} />
      )}
      <span className={`relative inline-flex h-2 w-2 rounded-full ${color}`} />
    </span>
  )
}

export function StatusBadge({ status }: { status: string }) {
  const tone =
    status === 'completed'
      ? 'badge-live'
      : status === 'error'
        ? 'badge-error'
        : status === 'cancelled'
          ? 'badge-muted'
          : 'badge-muted'
  return <span className={`badge ${tone}`}>{status}</span>
}
