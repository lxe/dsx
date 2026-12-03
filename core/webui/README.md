# webui

The chat UI served at `/` by `dsx-server` is [llama.cpp](https://github.com/ggml-org/llama.cpp)'s chat app
(`ui/apps/chat`, Llama Chat), by Georgi Gerganov and the ggml authors, MIT licensed: see
[LICENSE-llama.cpp](LICENSE-llama.cpp). `dist/` is its build output at the commit pinned in `build.sh`, embedded into
the server binary at compile time. The build names the app dsx, and `brand.py` puts `logo.svg` (the dsx turbine) into
llama.cpp's brand icons, so the in-app logo, the favicons and the app icons generated from them all show it.

```bash
./build.sh            # rebuild dist/ from the pinned llama.cpp commit (needs git, node 20+, npm, python3)
./build.sh <commit>   # or from another commit
```
