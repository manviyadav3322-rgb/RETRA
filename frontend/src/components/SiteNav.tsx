"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const NAV_ITEMS = [
  { href: "/", label: "Home", match: (path: string) => path === "/" },
  {
    href: "/analyse",
    label: "Analyse",
    match: (path: string) => path === "/analyse" || path.startsWith("/result"),
  },
  { href: "/history", label: "History", match: (path: string) => path.startsWith("/history") },
];

export function SiteNav() {
  const pathname = usePathname() ?? "/";

  return (
    <nav aria-label="Main navigation">
      <Link href="/">RETRA</Link>
      {NAV_ITEMS.map((item) => (
        <Link
          key={item.href}
          href={item.href}
          aria-current={item.match(pathname) ? "page" : undefined}
        >
          {item.label}
        </Link>
      ))}
    </nav>
  );
}
