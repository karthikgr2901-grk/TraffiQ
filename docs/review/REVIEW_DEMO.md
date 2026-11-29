# TraffiQ — College AI Review Demonstration Guide (Nov 30, 2026)

## 1. Startup Command (Windows PowerShell)
```powershell
cd "D:\TraffiQ 1"
python run.py
```
Open `http://127.0.0.1:5000` in your browser.

## 2. Step-by-Step Live Demonstration Flow
1. **Main Control Map (`/`)**:
   - Show Bengaluru default map, select **Koramangala** or **Indiranagar**, click **Run Prediction**, and show the synchronized prediction badge, hourly BTP chart, and AI recommendation without any request-cancellation errors.
   - Switch city selector to **Chennai** to demonstrate multi-city isolation and corridor speed predictions; switch back to **Bengaluru**.
2. **Traffic Calendar & Long-Weekend AI (`/calendar`)**:
   - Navigate to **November 2026** and click **2026-11-27** (*Kanakadasa Jayanti*, Karnataka DPAR Friday holiday) to show automatic **3-day official long-weekend detection** (`Nov 27–29`) and holiday-aware advisory trace.
3. **Multimodal Journey Planner (`/journey`)**:
   - Select **Indiranagar** to **Electronic City**, choose **Compare All Supported** and click **Plan Journey**.
   - Show distinct genuine mode estimates: **Car** (`driving`), **Walking** (`foot`, slower pedestrian path), **Cycling** (`bicycle`), **Namma Metro (BMRCL)** with Purple/Green/Yellow line colours and Majestic & RV Road interchanges (`A*` diagnostics), and **BMTC Bus** verified route numbers & boarding/alighting stops.
   - Show **Motorcycle** transparently marked `unsupported` on OSRM rather than relabelling Car routes.
4. **AI Reasoning & Graph Search (`/advisor`)**:
   - Click **"Why is HIGH traffic predicted in Koramangala?"** to show the live **Forward-Chaining Pipeline** (`Initial Facts -> Knowledge Base -> Rules Fired -> Conflict Resolution -> Backward-Chaining Goal Proof`).
   - Run the **Namma Metro Graph Search Lab** (`Indiranagar` -> `Electronic City`) and compare **BFS**, **Dijkstra**, and **A\*** side by side (hops, distance cost in km, expanded node count, execution time in ms).
5. **Models & Info (`/models`)**:
   - Show the candidate model comparison tables (`RoadMeanBaseline` vs `Ridge` vs `RF` vs `GBR` vs `HGB`), test MAE/RMSE/R², and documented dataset limitations.
6. **Admin News Publishing & Auto-Expiry (`/admin/login` -> `/admin`)**:
   - Sign in with the single administrator account (no secret key), publish a temporary traffic advisory with a JPEG/PNG image, Original Source URL, Recommended Alternative Route, and expiry timestamp; show it immediately on `/news`, and explain how request-time filtering + `cleanup_expired_news()` removes expired records and orphaned images automatically.
