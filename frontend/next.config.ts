import type { NextConfig } from "next";

/**
 * Optional same-origin proxy to the FastAPI backend. Set
 * NEXT_PUBLIC_API_BASE_URL=/api to use it (for example in a hosted preview
 * where localhost:8000 is not reachable from the browser). The default local
 * setup keeps NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 and does not use
 * this proxy.
 */
const backendOrigin = (process.env.RTO_BACKEND_ORIGIN ?? "http://127.0.0.1:8000").replace(
  /\/+$/,
  "",
);

const nextConfig: NextConfig = {
  reactStrictMode: true,
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${backendOrigin}/:path*` }];
  },
};

export default nextConfig;
