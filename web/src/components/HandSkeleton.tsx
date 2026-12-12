import { HAND_CONNECTIONS } from '../lib/constants'
import type { HandSample } from '../lib/samples'

type HandSkeletonProps = {
  sample: HandSample
  className?: string
}

export function HandSkeleton({ sample, className }: HandSkeletonProps) {
  const points = sample.points.map(([x, y]) => ({ x: x * 100, y: y * 100 }))

  return (
    <svg
      viewBox="-6 -6 112 112"
      className={className}
      role="img"
      aria-label={`Mẫu bàn tay cho ký hiệu ${sample.label}`}
    >
      <g
        stroke="var(--color-accent)"
        strokeWidth="1.6"
        strokeLinecap="round"
        fill="none"
      >
        {HAND_CONNECTIONS.map(([from, to]) => (
          <line
            key={`line-${from}-${to}`}
            x1={points[from].x}
            y1={points[from].y}
            x2={points[to].x}
            y2={points[to].y}
          />
        ))}
      </g>

      <g>
        {points.map((point, index) => (
          <g key={`point-${index}`}>
            <circle
              cx={point.x}
              cy={point.y}
              r={index === 0 ? 2.6 : 2}
              fill="var(--color-foreground)"
              stroke="var(--color-background)"
              strokeWidth="0.7"
            />
            <circle
              cx={point.x}
              cy={point.y}
              r={index === 0 ? 1.1 : 0.8}
              fill="var(--color-accent)"
            />
          </g>
        ))}
      </g>
    </svg>
  )
}
