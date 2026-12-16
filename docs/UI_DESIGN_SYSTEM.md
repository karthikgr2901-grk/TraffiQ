# TraffiQ Brand Identity & Liquid Glass UI Design System

## 1. Modern Vector Logo Suite (`app/static/icons/`)
- **Concept**: Geometric uppercase **Q** fused with a green -> amber -> red congestion gauge arc, ascending pulse arrow, and forward dash (`#102838`, `#247EA0`, `#249B8F`).
- **Assets**: `logo-mark.svg`, `logo-full.svg`, `favicon.svg` (plus preserved compatibility assets `traffiq-logo-light.svg`, `traffiq-logo-dark.svg`, `traffiq-mark.svg`). Tagline: *"Smart Traffic. Smarter Decisions."*

---

## 2. Simplified 5-Tab Information Architecture
- **1. Control Map (`/`, `/map`)**: Streamlined decision workspace (`Area`, `Road or area` incl. `"Entire area"`, `Date`, full-width `Travel time` dropdown, `Run Prediction`, `Use My Location`, 5 concise Liquid Glass decision cards, integrated 24-hour pattern chart, and `Open Journey Planner` / `Expand Map` controls). Dedicated `/prediction` route cleanly redirects (`302`) to `/peak-hours` (eliminating tab duplication).
- **2. Peak Hours & Calendar (`/peak-hours`, `/calendar`)**: Unified upcoming traffic schedule (`Today`, `Tomorrow`, `Next 7 Days`, `Next 14 Days`) plus mode-consistent Monthly Traffic Calendar with animated glass day drawer.
- **3. Journey Planner (`/journey`)**: Mode-specific road routing + BMRCL Namma Metro + BMTC guidance with commuter-friendly copy (prominent `"OSRM"` clutter removed, full attribution preserved).
- **4. Alerts & Feeds (`/news`, `/feed`)**: Uncropped news images (`object-fit: contain`), zoom/pan full-screen `#nwLightbox`, and 5 canonical Bengaluru agencies.
- **5. About TraffiQ (`/about`)**: Methodology transparency, verified data sources, AI architecture overview, and legal attributions.

---

## 3. Liquid Glass Material Tokens & Micro-Interactions (`app/static/css/traffiq.css`)
- **Surface Hierarchy**:
  - `--glass-dark`: `rgba(16, 40, 56, 0.84)` (header navbar & floating map bar)
  - `--glass-surface`: `rgba(241, 248, 252, 0.62)` (`backdrop-filter: blur(20px) saturate(155%)`)
  - `--glass-surface-strong`: `rgba(247, 251, 253, 0.84)` (decision cards, selectors, legends)
  - Fallbacks via `@supports not (backdrop-filter: blur(1px))` and `@media (prefers-reduced-transparency: reduce)`.
- **Palette & Semantic Congestion Badges**:
  - Accent Teal/Navy `#102838`, `#247EA0`, `#249B8F`
  - `LOW < 60%`: `#27966B` | `MODERATE (NEUTRAL) 60–84.9%`: `#D69B32` | `HIGH >= 85%`: `#D75656`
- **Constrained 3D Glass Micro-Interactions (`traffiq-core.js` + `traffiq.css`)**:
  - `.tq-tilt-card` applies subtle GPU `perspective(820px) rotateX/Y` tilt + radial specular highlight strictly inside `@media (hover: hover) and (prefers-reduced-motion: no-preference)`.
  - `.tq-cal-drawer-anim` animates the Calendar day-detail drawer smoothly; tabular numbers (`font-variant-numeric: tabular-nums`) keep all congestion scores & times aligned.
