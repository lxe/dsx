#!/bin/bash
# Rebuild webui/dist from llama.cpp's chat app (ui/apps/chat, MIT) at a pinned commit. Needs git, node 20+, npm.
# dsx-server embeds webui/dist at compile time and serves it at /. The app is named dsx, and logo.svg replaces
# llama.cpp's brand mark (the in-app logo, the favicons and the app icons generated from them).
set -euo pipefail
COMMIT=${1:-05b9db831}
here="$(cd "$(dirname "$0")" && pwd)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone -q --filter=blob:none --sparse https://github.com/ggml-org/llama.cpp "$tmp/llama.cpp"
cd "$tmp/llama.cpp"
git checkout -q "$COMMIT"
git sparse-checkout set --no-cone /LICENSE '/ui/*'
cd ui/apps/chat
sed -i "s|'Local AI chat interface powered by llama.cpp'|'Local DeepSeek chat with dsx (web UI from llama.cpp)'|" src/lib/constants/pwa.constants.ts
grep -q "chat with dsx" src/lib/constants/pwa.constants.ts
NODE_ENV=development npm ci --no-audit --no-fund --include=dev
# llama.cpp draws its logo from @ggml-org/llama-brand: brand.py puts the dsx turbine into every icon and favicon there.
brand=node_modules/@ggml-org/llama-brand/logo/svg
python3 "$here/brand.py" "$here/logo.svg" "$brand/icon" "$brand/app/web"
VITE_PUBLIC_APP_NAME=dsx npm run build
rm -rf "$here/dist"
cp -r dist "$here/dist"
cp ../../../LICENSE "$here/LICENSE-llama.cpp"
echo "webui/dist rebuilt from llama.cpp $COMMIT"
