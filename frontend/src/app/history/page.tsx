import type { Metadata } from "next";
import { HistoryClient } from "@/components/HistoryClient";

export const metadata: Metadata = {
  title: "Past predictions",
};

export default function HistoryPage() {
  return <HistoryClient />;
}
