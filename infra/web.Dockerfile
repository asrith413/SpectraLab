FROM node:24-bookworm-slim AS build
WORKDIR /src
RUN npm install --global pnpm@11.25.0
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY . .
ARG NEXT_PUBLIC_SPECTRA_API
ARG NEXT_PUBLIC_SUPABASE_URL
ARG NEXT_PUBLIC_SUPABASE_KEY
ENV NEXT_PUBLIC_SPECTRA_API=$NEXT_PUBLIC_SPECTRA_API NEXT_PUBLIC_SUPABASE_URL=$NEXT_PUBLIC_SUPABASE_URL NEXT_PUBLIC_SUPABASE_KEY=$NEXT_PUBLIC_SUPABASE_KEY
RUN pnpm build
FROM nginx:alpine
COPY --from=build /src/out /usr/share/nginx/html
COPY infra/nginx.conf /etc/nginx/conf.d/default.conf
