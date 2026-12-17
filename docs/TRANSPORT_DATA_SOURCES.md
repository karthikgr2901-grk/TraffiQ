# TraffiQ Bengaluru Transport Data Sources & Verification Log

**Verified Date**: 2026-12-17  
**Canonical Data Bundles**:
- `Data/transit/bmrcl_metro_network.json` (Routable Operational Namma Metro Graph & OSM Tracks)
- `Data/transit/bmtc_compact.json` (Verified BMTC Stops & Routes)
- `Data/transit/bengaluru_transport_layers.json` (Upcoming Metro, SWR Railways, K-RIDE BSRP Suburban Rail & Bus/Rail Hubs)

---

## 1. Operational Namma Metro (`Operational Metro` Layer)
- **Authority / Source**: Bangalore Metro Rail Corporation Ltd. (BMRCL — [english.bmrc.co.in](https://english.bmrc.co.in/)) & OpenStreetMap Subway Route Relations (`7841332`, `7842288`, `14938553`, `6119472`), cross-checked against `Data/transit/wp_metro_raw.txt`.
- **Lines & Status (103.6 km operational)**:
  - **Purple Line (`#7E3F98`)**: 37 stations (Whitefield Kadugodi – Challaghatta) — Operational.
  - **Green Line (`#00A651`)**: 32 stations (Madavara – Silk Institute) — Operational.
  - **Yellow Line (`#D4A017`)**: 16 stations (RV Road – Delta Electronics Bommasandra) — Operational.
  - **Pink Line Operational Elevated Section (`#D81B60`)**: 6 stations (Kalena Agrahara – Tavarekere / S.G. Palya, opened Nov 2026) — Operational.
- **Geometry & Routing**: Real OpenStreetMap `174` track geometries + verified interchange penalties. Strictly separated from unopened extensions.

---

## 2. Upcoming Namma Metro Projects (`Upcoming Metro` Layer)
- **Sources**: BMRCL Official Phase 2 / 2A / 2B / Phase 3 project updates ([english.bmrc.co.in](https://english.bmrc.co.in/)), cross-checked via Wikipedia & OpenStreetMap Photon coordinates.
- **Verified Corridors (Strictly Non-Routable — `"Not available for current journeys"`)**:
  - **Pink Line Underground Extension (`#D81B60`, S.G. Palya – Nagawara, 12 new underground stations)**: *Under Construction / Testing* (BMRCL target mid-2027).
  - **Blue Line Phase 2A — ORR (`#1976D2`, Central Silk Board – KR Puram, 13 stations)**: *Under Trial Runs since Nov 2026* (BMRCL target mid-2027).
  - **Blue Line Phase 2B — Airport Corridor (`#1976D2`, KR Puram – Hebbala – KIAL Terminals)**: *Under Construction* (2027–2028 target).
  - **Orange Line Phase 3 — ORR West (`#E65100`, JP Nagar 4th Phase – Kempapura)**: *Approved / Pre-Construction*.
- **Limitation**: Uses verified station coordinates joined via labelled **schematic corridor alignments** (not engineering CAD tracks).

---

## 3. Existing Indian Railways Network & Major Terminals (`Railways` & `Railway Stations` Layers)
- **Authority / Source**: South Western Railway (SWR, Indian Railways — [swr.indianrailways.gov.in](https://swr.indianrailways.gov.in/)), cross-checked via Wikipedia & OpenStreetMap/Nominatim/Photon coordinates (`task-2576`, `task-2591`).
- **6 Major Verified Terminals**:
  - KSR Bengaluru City Junction (`SBC`): `12.9781, 77.5696`
  - Yesvantpur Junction (`YPR`): `13.0192, 77.5533`
  - Sir M. Visvesvaraya Terminal (`SMVB`, Baiyappanahalli): `12.9997, 77.6412`
  - Bengaluru Cantonment (`BNC`): `12.9935, 77.5972`
  - Krishnarajapuram (`KJM`): `13.0006, 77.6743`
  - Yelahanka Junction (`YNK`): `13.1050, 77.5919`
- **Additional Verified Halts (14 stations)**: Kengeri (`KGI`), Nayandahalli (`NYH`), Bengaluru East (`BNCE`), Baiyyappanahalli (`BYPL`), Banaswadi (`BAND`), Hebbal (`HEB`), Chikkabanavara (`BAW`), Whitefield (`WFD`), Hoodi Halt (`HDIH`), Belandur Road (`BLRR`), Carmelaram (`CRLM`), Heelalige (`HLE`), Devanahalli (`DHL`), Rajanukunte (`RNN`).
- **Limitation**: Informational corridor alignments connecting verified station coordinates; passenger train schedules and fares are not invented or routed.

---

## 4. Bengaluru Suburban Railway Project (`Suburban Rail` Layer)
- **Authority / Source**: Rail Infrastructure Development Company (Karnataka) Ltd. — **K-RIDE** ([kride.in](https://kride.in/)) official BSRP corridor documentation (`148.17 km` total).
- **Verified Project Status**: **0 km operational** as of Dec 2026 (initial section targets 2028–2030). Explicitly excluded from Journey Planner recommendations (`"Not available for current journeys"`).
- **4 Verified Corridors (Schematic Alignments)**:
  1. **Corridor 1 — Sampige Line** (KSR Bengaluru – Yelahanka – Devanahalli / KIA): *Approved / Preliminary Works*.
  2. **Corridor 2 — Mallige Line** (Baiyappanahalli / Benniganahalli – Yesvantpur – Chikkabanavara): *Active Civil Construction* (furthest along).
  3. **Corridor 3 — Parijaata Line** (Kengeri – KSR Bengaluru – KR Puram – Whitefield): *Approved / Pre-Construction Utility Shifting*.
  4. **Corridor 4 — Kanaka Line** (Heelalige – Carmelaram – Benniganahalli – Yelahanka – Rajanukunte): *Active Civil Construction*.

---

## 5. Major Bus Stations & TTMCs (`Bus Stations` Layer)
- **Sources**: BMTC (`https://mybmtc.karnataka.gov.in/`, verified against `Data/transit/bmtc_compact.json` stop coordinates), KSRTC (`https://ksrtc.in/`), and OpenStreetMap/Wikipedia.
- **12 Verified Terminals**: Kempegowda Bus Station (`Majestic KBS`), Shanthinagar TTMC, Mysuru Road Satellite Bus Station (`MCTC`), Yeshwanthpur TTMC, Banashankari TTMC, Koramangala TTMC, Dr. B.R. Ambedkar Terminal (`Domlur TTMC`), Jayanagar TTMC, Vijayanagar TTMC, Kengeri TTMC, Shivajinagar Bus Station, and Whitefield TTMC.
- **Attribution**: Map rendering & coordinates © OpenStreetMap contributors (`ODbL`), official transit details via BMRCL, K-RIDE, SWR, BMTC & KSRTC. Bus platform numbers and unverified departure timetables are excluded.
