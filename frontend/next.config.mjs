/** @type {import('next').NextConfig} */
const isTauriExport =
  process.env.NEXT_BUILD_TARGET === 'export' ||
  process.env.NEXT_BUILD_TARGET === 'tauri' ||
  Boolean(process.env.TAURI_ENV_PLATFORM);

const backendUrl = (
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_BACKEND_INTERNAL_URL ||
  'http://127.0.0.1:8000'
).replace(/\/+$/, '');

const nextConfig = {
  output: isTauriExport ? 'export' : 'standalone',
  trailingSlash: true,
  ...(isTauriExport
    ? {}
    : {
        skipTrailingSlashRedirect: true,
        compress: false,
        experimental: {
          proxyTimeout: 300_000,
        },
        async rewrites() {
          return [
            {
              source: '/api/v1/:path*',
              destination: `${backendUrl}/api/v1/:path*`,
            },
            {
              source: '/health',
              destination: `${backendUrl}/health`,
            },
            {
              source: '/ready',
              destination: `${backendUrl}/ready`,
            },
          ];
        },
      }),
  images: {
    unoptimized: true,
  },
};

export default nextConfig;
