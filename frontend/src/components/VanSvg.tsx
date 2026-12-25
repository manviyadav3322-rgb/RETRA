import type { CSSProperties } from "react";

/**
 * Shared RETRA delivery van. The same shape is used on the landing button,
 * the submit trip overlay and the result / history road tracks.
 * `animate` enables the landing van's parts (door, parcel, spokes, check).
 */
export function VanSvg({
  animate = false,
  className,
  style,
}: {
  animate?: boolean;
  className?: string;
  style?: CSSProperties;
}) {
  if (!animate) {
    return (
      <svg viewBox="0 0 182 72" aria-hidden="true" className={className} style={style}>
        <VanShape />
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 530 92" aria-hidden="true" className={className} style={style}>
      <path d="M0 72H530" stroke="#3d3b39" strokeWidth="1.5" />
      <path d="M14 82H530" stroke="#55514d" strokeWidth="2.5" strokeDasharray="22 40" />
      <VanShape animatedParts />
    </svg>
  );
}

function VanShape({ animatedParts = false }: { animatedParts?: boolean }) {
  if (animatedParts) {
    return (
      <>
        <text
          data-label
          x="265"
          y="48"
          textAnchor="middle"
          fontSize="19"
          fontWeight="600"
          fill="#f4eee3"
        >
          Analyse an order
        </text>
        <g data-van transform="translate(-200 0)">
          <path d="M0 14q0-5 5-5h118v49H0z" fill="#f4eee3" />
          <path d="M123 22h30l17 17q11 1 11 8v11h-58z" fill="#f4eee3" />
          <path d="M128 25h11v13h-11zM143 25h9l13 13h-22z" fill="#2d2b27" />
          <path d="M0 45h181v7H0z" fill="#e7aa53" />
          <text x="6" y="31" fontSize="6.5" fontWeight="800" fill="#1d1b17">
            RETRA
          </text>
          <rect x="41" y="14" width="53" height="40" fill="#171513" stroke="#bfb6a5" strokeWidth="2" />
          <g data-load opacity="0">
            <rect x="55" y="30" width="24" height="24" fill="#bd8a56" />
            <path d="M67 30v24M55 41h24" stroke="#e7aa53" strokeWidth="3" />
          </g>
          <rect data-door x="42" y="15" width="51" height="38" fill="#e4ddcf" />
          <g fill="#1d1b17" stroke="#f4eee3">
            <circle cx="29" cy="60" r="11" />
            <circle cx="153" cy="60" r="11" />
          </g>
          <path d="M22 60h14M29 53v14" stroke="#f4eee3" strokeWidth="2" data-spoke="0" />
          <path d="M146 60h14M153 53v14" stroke="#f4eee3" strokeWidth="2" data-spoke="1" />
        </g>
        <g data-box opacity="0">
          <rect x="-12" y="-24" width="24" height="24" fill="#bd8a56" />
          <path d="M0-24V0M-12-13h24" stroke="#e7aa53" strokeWidth="3" />
          <rect x="-8" y="-21" width="6" height="5" fill="#dbc6b0" />
        </g>
        <path
          data-check
          d="M250 40l11 11 20-22"
          fill="none"
          stroke="#bae863"
          strokeWidth="6"
          strokeLinecap="round"
          opacity="0"
        />
      </>
    );
  }

  return (
    <>
      <path d="M0 14q0-5 5-5h118v49H0z" fill="#f4eee3" />
      <path d="M123 22h30l17 17q11 1 11 8v11h-58z" fill="#f4eee3" />
      <path d="M128 25h11v13h-11zM143 25h9l13 13h-22z" fill="#2d2b27" />
      <path d="M0 45h181v7H0z" fill="#e7aa53" />
      <text x="6" y="31" fontSize="6.5" fontWeight="800" fill="#1d1b17">
        RETRA
      </text>
      <rect x="41" y="14" width="53" height="40" fill="#171513" stroke="#bfb6a5" strokeWidth="2" />
      <g opacity="1">
        <rect x="55" y="30" width="24" height="24" fill="#bd8a56" />
        <path d="M67 30v24M55 41h24" stroke="#e7aa53" strokeWidth="3" />
      </g>
      <g fill="#1d1b17" stroke="#f4eee3">
        <circle cx="29" cy="60" r="11" />
        <circle cx="153" cy="60" r="11" />
      </g>
      <path d="M22 60h14M29 53v14" stroke="#f4eee3" strokeWidth="2" />
      <path d="M146 60h14M153 53v14" stroke="#f4eee3" strokeWidth="2" />
    </>
  );
}
