"use client";

import { useEffect, useRef } from "react";

interface Bit {
  x: number;
  y: number;
  vx: number;
  vy: number;
  a: number;
  age: number;
  coin: boolean;
}

/** Subtle cursor trail of tiny parcels and coins on the landing page. */
export function CursorTrail() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      ctx = null;
    }
    if (!ctx) return;
    const context = ctx;

    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const finePointer = window.matchMedia("(pointer: fine)").matches;
    if (calm || !finePointer) return;

    let width = window.innerWidth;
    let height = window.innerHeight;
    function size() {
      width = window.innerWidth;
      height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas!.width = width * dpr;
      canvas!.height = height * dpr;
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    size();

    const bits: Bit[] = [];
    let last: { x: number; y: number } | null = null;
    let count = 0;

    function onPointerMove(event: PointerEvent) {
      const target = event.target as Element | null;
      if (target?.closest(".tray")) {
        last = null;
        return;
      }
      const x = event.clientX;
      const y = event.clientY;
      if (!last) {
        last = { x, y };
        return;
      }
      if (Math.hypot(x - last.x, y - last.y) < 46) return;
      bits.push({
        x,
        y: y + 12,
        vx: Math.max(-80, Math.min(80, (x - last.x) * 1.3)),
        vy: -50,
        a: Math.random() * 6,
        age: 0,
        coin: ++count % 3 === 0,
      });
      last = { x, y };
      if (bits.length > 26) bits.shift();
    }

    let raf = 0;
    let previous = performance.now();

    function tick(now: number) {
      const dt = Math.min(0.05, (now - previous) / 1000);
      previous = now;
      context.clearRect(0, 0, width, height);
      for (let i = bits.length - 1; i >= 0; i -= 1) {
        const bit = bits[i];
        bit.age += dt;
        if (bit.age > 1.3) {
          bits.splice(i, 1);
          continue;
        }
        bit.vy += 480 * dt;
        bit.x += bit.vx * dt;
        bit.y += bit.vy * dt;
        bit.a += 2 * dt;
        context.save();
        context.translate(bit.x, bit.y);
        context.rotate(bit.a);
        context.globalAlpha = 0.8 * (1 - bit.age / 1.3);
        if (bit.coin) {
          context.fillStyle = "#d9d9d9";
          context.beginPath();
          context.ellipse(
            0,
            0,
            4.5 * Math.max(0.2, Math.abs(Math.cos(bit.age * 9))),
            4.5,
            0,
            0,
            7,
          );
          context.fill();
        } else {
          context.fillStyle = "#bd8a56";
          context.fillRect(-6, -5, 12, 10);
          context.fillStyle = "#e7aa53";
          context.fillRect(-1.5, -5, 3, 10);
        }
        context.restore();
      }
      raf = requestAnimationFrame(tick);
    }

    window.addEventListener("resize", size);
    window.addEventListener("pointermove", onPointerMove);
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", size);
      window.removeEventListener("pointermove", onPointerMove);
    };
  }, []);

  return <canvas ref={canvasRef} className="trail" aria-hidden="true" />;
}
