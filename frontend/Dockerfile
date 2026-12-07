FROM node:22-alpine AS build
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN mkdir -p /app/public

ARG BACKEND_URL=http://backend:8000
ARG NEXT_PUBLIC_WEB_DEMO=true
ARG NEXT_PUBLIC_API_URL=
ARG NEXT_PUBLIC_DESKTOP_TOKEN=quantiva-web-demo-token

ENV BACKEND_URL=${BACKEND_URL} \
    NEXT_PUBLIC_WEB_DEMO=${NEXT_PUBLIC_WEB_DEMO} \
    NEXT_PUBLIC_API_URL=${NEXT_PUBLIC_API_URL} \
    NEXT_PUBLIC_DESKTOP_TOKEN=${NEXT_PUBLIC_DESKTOP_TOKEN} \
    NEXT_TELEMETRY_DISABLED=1

RUN npm run build

FROM node:22-alpine AS runtime
WORKDIR /app

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000

COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
COPY --from=build --chown=node:node /app/public ./public

USER node
EXPOSE 3000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
  CMD wget -qO- http://127.0.0.1:${PORT:-3000}/ >/dev/null || exit 1

CMD ["node", "server.js"]
