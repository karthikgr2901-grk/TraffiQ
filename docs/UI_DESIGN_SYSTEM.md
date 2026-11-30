# TraffiQ Brand Identity & Liquid Glass UI Design System

## 1. Modern Vector Logo Suite (`app/static/icons/`)
- **Concept**: Geometric uppercase **Q** fused with an ascending urban mobility curve and teal/emerald navigation endpoint (`#142B38`, `#247A97`, `#29956A`).
- **Variants**:
  - `traffiq-logo-light.svg`: Horizontal dark-header wordmark (`#F0F7FA` + `#53B3CF` accent)
  - `traffiq-logo-dark.svg`: Horizontal light-background wordmark (`#142B38` + `#247A97` accent)
  - `traffiq-mark.svg`: Standalone vector icon mark
  - `favicon.svg`: `36×36` rounded-square app favicon

## 2. Liquid Glass Material Tokens (`app/static/css/traffiq.css`)
- `--glass-surface: rgba(239, 248, 252, 0.52)` (panels, floating drawers)
- `--glass-surface-strong: rgba(244, 249, 252, 0.78)` (text-dense cards, forms, legends)
- `--glass-dark: rgba(20, 43, 56, 0.78)` (sticky navigation bar & floating map toolbar)
- `--glass-border: rgba(255, 255, 255, 0.58)` & `--glass-highlight: rgba(255, 255, 255, 0.74)`
- `--glass-blur: 20px` with `@supports not (backdrop-filter: blur(1px))` solid accessible fallbacks

## 3. Colour & Typography System
- **Palette**: Primary Deep Navy `#142B38`, Secondary Teal `#247A97`, Muted Slate `#536D7A`, Glass White `#F0F7FA`, Canvas Background `#DCE9EE`, Primary Text `#142A35`, Secondary Text `#526875`.
- **Semantic Traffic Badges**: `LOW` `#29956A` (Green), `NEUTRAL` `#D69B32` (Amber), `HIGH` `#C94C4C` (Red), `UNKNOWN` `#8B9BA5` (Grey).
- **Typography**: `IBM Plex Sans` with `font-variant-numeric: tabular-nums` on all scores, times, and distances.
- **High-DPI Rendering**: Vector SVG icons & logos, `object-fit: contain` full-aspect advisory images with full-screen lightbox zoom/pan (`news.html`), and `devicePixelRatio >= 2` Chart.js canvas rendering (`traffiq-charts.js`).
