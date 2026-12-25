import type { Metadata } from "next";
import { OrderForm } from "@/components/OrderForm";
import { SiteNav } from "@/components/SiteNav";

export const metadata: Metadata = {
  title: "Analyse an order",
};

export default function AnalysePage() {
  return (
    <section className="app">
      <SiteNav />
      <OrderForm />
    </section>
  );
}
