import { VanSvg } from "./VanSvg";

/** Road-style risk visualization: the van parks at the score position (0 to 100). */
export function RouteTrack({ score }: { score: number }) {
  const clamped = Math.max(0, Math.min(100, score));
  return (
    <>
      <div className="track" role="img" aria-label={`Score ${clamped} of 100`}>
        <VanSvg style={{ left: `calc((100% - 110px) * ${clamped / 100})` }} />
      </div>
      <div className="ends">
        <span>0, lower risk</span>
        <span>100, higher risk</span>
      </div>
    </>
  );
}
