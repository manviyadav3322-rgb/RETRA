"use client";

import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { VanSvg } from "./VanSvg";

const segment = (t: number, a: number, b: number) => Math.max(0, Math.min(1, (t - a) / (b - a)));
const ease = (p: number) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
const RUN_SECONDS = 3.6;
const CALM_OFFSET_MS = 3400;

/** Landing call to action: the van loads a parcel, drives off, then opens /analyse. */
export function DepotButton() {
  const router = useRouter();
  const [busy, setBusy] = useState(false);

  const svgRef = useRef<SVGSVGElement>(null);
  const rafRef = useRef(0);
  const startRef = useRef<number | null>(null);
  const busyRef = useRef(false);

  useEffect(() => {
    return () => {
      cancelAnimationFrame(rafRef.current);
    };
  }, []);

  function drawScene(t: number) {
    const svg = svgRef.current;
    if (!svg) return;
    const van = svg.querySelector<SVGGElement>("[data-van]");
    const box = svg.querySelector<SVGGElement>("[data-box]");
    const door = svg.querySelector<SVGRectElement>("[data-door]");
    const load = svg.querySelector<SVGGElement>("[data-load]");
    const label = svg.querySelector<SVGTextElement>("[data-label]");
    const check = svg.querySelector<SVGPathElement>("[data-check]");
    const spokes = svg.querySelectorAll<SVGPathElement>("[data-spoke]");

    const x =
      t < 2.3 ? -200 + 350 * ease(segment(t, 0, 1)) : 150 + 400 * ease(segment(t, 2.3, 3.2));
    van?.setAttribute("transform", `translate(${x} 0)`);
    spokes.forEach((spoke, index) => {
      spoke.setAttribute("transform", `rotate(${x * 5} ${index ? 153 : 29} 60)`);
    });
    const open = ease(segment(t, 1, 1.3)) - ease(segment(t, 2, 2.3));
    door?.setAttribute("height", String(38 * (1 - open) + 3));
    const p = segment(t, 1.3, 2);
    box?.setAttribute(
      "transform",
      `translate(${400 - 183 * ease(p)} ${72 - 18 * p - Math.sin(Math.PI * p) * 34})`,
    );
    box?.setAttribute("opacity", t > 0.7 && p < 1 ? "1" : "0");
    load?.setAttribute("opacity", p >= 1 ? "1" : "0");
    label?.setAttribute("opacity", t < 0.25 ? String(1 - t * 4) : "0");
    check?.setAttribute("opacity", String(segment(t, 3.1, 3.4)));
  }

  function resetScene() {
    const svg = svgRef.current;
    if (!svg) return;
    svg.querySelector<SVGGElement>("[data-van]")?.setAttribute("transform", "translate(-200 0)");
    svg.querySelector<SVGGElement>("[data-box]")?.setAttribute("opacity", "0");
    svg.querySelector<SVGGElement>("[data-load]")?.setAttribute("opacity", "0");
    svg.querySelector<SVGRectElement>("[data-door]")?.setAttribute("height", "38");
    svg.querySelector<SVGTextElement>("[data-label]")?.setAttribute("opacity", "1");
    svg.querySelector<SVGPathElement>("[data-check]")?.setAttribute("opacity", "0");
    svg.querySelectorAll<SVGPathElement>("[data-spoke]").forEach((spoke) => {
      spoke.removeAttribute("transform");
    });
  }

  function handleClick() {
    if (busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    const calm =
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    startRef.current = performance.now() - (calm ? CALM_OFFSET_MS : 0);

    const tick = (now: number) => {
      const start = startRef.current;
      if (start === null) return;
      const t = (now - start) / 1000;
      drawScene(t);
      if (t > RUN_SECONDS) {
        startRef.current = null;
        busyRef.current = false;
        setBusy(false);
        resetScene();
        router.push("/analyse");
        return;
      }
      rafRef.current = requestAnimationFrame(tick);
    };
    rafRef.current = requestAnimationFrame(tick);
  }

  return (
    <button type="button" aria-label="Analyse an order" aria-busy={busy || undefined} onClick={handleClick}>
      <svg ref={svgRef} viewBox="0 0 530 92" aria-hidden="true">
        <VanSvg animate />
      </svg>
    </button>
  );
}
