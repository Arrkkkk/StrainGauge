# Local tools for building the paper

Recorded 2026-12-17, after the first successful local build of `paper/main.pdf`
with `bash scripts/build_paper.sh`.

Tectonic 0.17.0 was already installed through Homebrew. `brew install tectonic`
upgraded it to 0.17.0_1 and upgraded its Homebrew dependencies. Every one of
those dependencies is also used by other installed formulae (cairo, pango,
poppler, tesseract, openjdk and others), so `brew autoremove` keeps them unless
those formulae are removed too.

| Item | Path | Size |
|---|---|---|
| tectonic (prefix) | `/opt/homebrew/opt/tectonic` -> `/opt/homebrew/Cellar/tectonic/0.17.0_1` | 19M |
| tectonic (Cellar folder) | `/opt/homebrew/Cellar/tectonic` | 19M |
| tectonic package cache | `~/Library/Caches/TectonicProject.Tectonic` | 50M |
| Homebrew download of the tectonic bottle | `~/Library/Caches/Homebrew/tectonic--0.17.0_1` (link into `downloads/`) | removed by `brew cleanup` |
| dependency brotli | `/opt/homebrew/Cellar/brotli` | 1.8M |
| dependency cairo | `/opt/homebrew/Cellar/cairo` | 4.5M |
| dependency fontconfig | `/opt/homebrew/Cellar/fontconfig` | 2.0M |
| dependency freetype | `/opt/homebrew/Cellar/freetype` | 2.9M |
| dependency gettext | `/opt/homebrew/Cellar/gettext` | 40M |
| dependency graphite2 | `/opt/homebrew/Cellar/graphite2` | 292K |
| dependency harfbuzz | `/opt/homebrew/Cellar/harfbuzz` | 16M |
| dependency icu4c@79 | `/opt/homebrew/Cellar/icu4c@79` | 85M |
| dependency json-c | `/opt/homebrew/Cellar/json-c` | 424K |
| dependency libpng | `/opt/homebrew/Cellar/libpng` | 1.3M |
| dependency libunistring | `/opt/homebrew/Cellar/libunistring` | 5.7M |
| dependency libx11 | `/opt/homebrew/Cellar/libx11` | 9.7M |
| dependency libxau | `/opt/homebrew/Cellar/libxau` | 192K |
| dependency libxcb | `/opt/homebrew/Cellar/libxcb` | 15M |
| dependency libxdmcp | `/opt/homebrew/Cellar/libxdmcp` | 172K |
| dependency libxext | `/opt/homebrew/Cellar/libxext` | 696K |
| dependency libxrender | `/opt/homebrew/Cellar/libxrender` | 244K |
| dependency lzo | `/opt/homebrew/Cellar/lzo` | 640K |
| dependency pcre2 | `/opt/homebrew/Cellar/pcre2` | 7.5M |
| dependency pixman | `/opt/homebrew/Cellar/pixman` | 1.4M |
| dependency xorgproto | `/opt/homebrew/Cellar/xorgproto` | 4.5M |
| Python package pypdf 7.4.1 (.venv) | `.venv/lib/python3.12/site-packages/pypdf` (+ `pypdf-7.4.1.dist-info`) | 4.1M (+32K) |

## Removing them

Run `bash scripts/remove_local_tools.sh` (or `--dry-run` to only print). It
runs these commands:

```bash
brew uninstall tectonic
brew autoremove        # only formulae nothing else needs; skipped if it would remove anything not listed above
rm -rf ~/Library/Caches/TectonicProject.Tectonic
brew cleanup tectonic brotli cairo fontconfig freetype gettext graphite2 harfbuzz icu4c@79 json-c libpng libunistring libx11 libxau libxcb libxdmcp libxext libxrender lzo pcre2 pixman xorgproto
```

`brew cleanup` is limited to the formulae listed here, so it does not touch
other Homebrew downloads or old versions.

The `.venv` items (pypdf) live inside the repository folder and are removed
with it.
