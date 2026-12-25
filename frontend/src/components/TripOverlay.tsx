import { VanSvg } from "./VanSvg";

/** Full-screen van crossing shown while the order is analysed. */
export function TripOverlay() {
  return (
    <div className="trip" role="presentation" aria-hidden="true">
      <VanSvg />
    </div>
  );
}
