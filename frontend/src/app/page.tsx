import type { Metadata } from "next";
import Link from "next/link";
import { CursorTrail } from "@/components/CursorTrail";
import { DepotButton } from "@/components/DepotButton";

export const metadata: Metadata = {
  title: "RETRA — Analyse an order",
};

export default function HomePage() {
  return (
    <>
      <CursorTrail />
      <main className="landing">
        <h1>RETRA</h1>
        <div className="tray">
          <DepotButton />
        </div>
        <Link className="link" href="/history">
          Past predictions
        </Link>
      </main>
      <p className="status-note" role="note">
        Experimental prototype. Predicts customer product returns, not COD RTO. The
        return-risk score is not a verified probability.
      </p>
    </>
  );
}
