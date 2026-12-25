"use client";

import Link from "next/link";
import { useState } from "react";
import { useLocalHistory } from "@/hooks/useLocalHistory";
import { formatDate, formatRef, roadScore } from "@/lib/format";
import { clearHistory } from "@/lib/history";
import { RtoModelDetails } from "./RtoModelDetails";
import { SiteNav } from "./SiteNav";
import { VanSvg } from "./VanSvg";

export function HistoryClient() {
  const history = useLocalHistory();
  const [confirming, setConfirming] = useState(false);

  return (
    <section className="app">
      <SiteNav />
      <h2>Past predictions</h2>
      {history.length === 0 ? (
        <>
          <div className="track" aria-hidden="true">
            <VanSvg />
          </div>
          <h3 className="empty-title">No predictions yet</h3>
          <p className="history-note">Your first analysed order will be listed here.</p>
          <Link className="act" href="/analyse">
            Analyse an order
          </Link>
        </>
      ) : (
        <>
          <p className="history-note">
            Orders analysed in this browser. Open one to see its result.
          </p>
          <div className="head" aria-hidden="true">
            <span>Order</span>
            <span>Date</span>
            <span>Risk score</span>
            <span>Outcome</span>
          </div>
          <div>
            {history.map((entry) => {
              const score = roadScore(entry.result.return_risk_score);
              const flagged = entry.result.predicted_class === 1;
              const hi = flagged ? " hi" : "";
              return (
                <Link
                  className="row"
                  key={entry.id}
                  href={`/result/${encodeURIComponent(entry.id)}`}
                  aria-label={`${formatRef(entry.id)}, ${formatDate(entry.createdAt)}, score ${score} of 100, ${flagged ? "Likely return" : "Likely kept"}`}
                >
                  <span>{formatRef(entry.id)}</span>
                  <span>{formatDate(entry.createdAt)}</span>
                  <span className={`bar${hi}`}>
                    <b>{score}</b>
                    <i style={{ width: `${score * 0.7}%` }} />
                  </span>
                  <span className={`tag${hi}`}>{flagged ? "Likely return" : "Likely kept"}</span>
                </Link>
              );
            })}
          </div>
          <div style={{ marginTop: 24 }}>
            {confirming ? (
              <div className="confirm-row">
                <span>Clear all {history.length} saved predictions?</span>
                <button
                  type="button"
                  className="plain"
                  onClick={() => {
                    clearHistory();
                    setConfirming(false);
                  }}
                >
                  Yes, clear all
                </button>
                <button type="button" className="plain" onClick={() => setConfirming(false)}>
                  Cancel
                </button>
              </div>
            ) : (
              <button type="button" className="plain" onClick={() => setConfirming(true)}>
                Clear history
              </button>
            )}
          </div>
        </>
      )}
      <RtoModelDetails />
    </section>
  );
}
