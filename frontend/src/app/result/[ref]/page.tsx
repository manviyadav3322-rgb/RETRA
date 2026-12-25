import type { Metadata } from "next";
import { ResultClient } from "./ResultClient";

export const metadata: Metadata = {
  title: "Prediction result",
};

export default function ResultPage() {
  return <ResultClient />;
}
