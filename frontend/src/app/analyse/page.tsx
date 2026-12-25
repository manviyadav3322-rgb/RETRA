import type { Metadata } from "next";
import { AnalyseClient } from "@/components/AnalyseClient";
import { SiteNav } from "@/components/SiteNav";

export const metadata: Metadata = {
  title: "Analyse an order",
};

export default function AnalysePage() {
  return (
    <section className="app">
      <SiteNav />
      <AnalyseClient />
    </section>
  );
}
