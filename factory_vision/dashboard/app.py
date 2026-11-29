"""Analytics dashboard.   streamlit run dashboard/app.py

Shows: people on the floor now, who was seen where and when, attendance (first/last seen per worker),
zone dwell time, restricted-zone alerts, unknown faces, occupancy over time.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import create_engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import db_url, load_settings  # noqa: E402
from fv.db import make_session_factory  # noqa: E402

st.set_page_config(page_title="Factory Vision", layout="wide")
url = db_url(load_settings())
make_session_factory(url)  # creates tables if the DB is new
engine = create_engine(url)


def q(sql: str, **params) -> pd.DataFrame:
    return pd.read_sql_query(sql, engine, params=params)


st.title("Factory Vision analytics")
c1, c2, c3 = st.columns(3)
day = c1.date_input("Day", datetime.now().date())
start = datetime.combine(day, datetime.min.time())
end = start + timedelta(days=1)
cams = q("SELECT DISTINCT camera_id FROM tracks ORDER BY camera_id")["camera_id"].tolist()
cam_sel = c2.multiselect("Cameras", cams, default=cams)
if c3.button("Refresh"):
    st.rerun()
if not cam_sel:
    st.info("No data yet. Start the pipeline:  python run.py")
    st.stop()
cam_list = ",".join(f"'{c}'" for c in cam_sel if c.replace("_", "").isalnum())

# ---- live
recent = datetime.now() - timedelta(seconds=30)
live = q(f"""SELECT t.camera_id, COALESCE(p.name, 'unknown') AS person, t.track_id, t.last_seen
             FROM tracks t LEFT JOIN persons p ON p.id = t.person_id
             WHERE t.last_seen >= :r AND t.camera_id IN ({cam_list}) ORDER BY t.camera_id""", r=recent)
m1, m2, m3 = st.columns(3)
m1.metric("People visible now", len(live))
m2.metric("Identified now", int((live["person"] != "unknown").sum()) if len(live) else 0)
alerts = q(f"""SELECT COUNT(*) AS n FROM events WHERE kind='restricted_zone' AND ts BETWEEN :s AND :e
               AND camera_id IN ({cam_list})""", s=start, e=end)["n"].iloc[0]
m3.metric("Restricted-zone alerts today", int(alerts))
st.dataframe(live, use_container_width=True, hide_index=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Attendance", "Zones", "Alerts", "Unknown faces", "Occupancy"])

with tab1:
    att = q(f"""SELECT p.name, MIN(t.first_seen) AS first_seen, MAX(t.last_seen) AS last_seen,
                       COUNT(DISTINCT t.camera_id) AS cameras, COUNT(*) AS sightings
                FROM tracks t JOIN persons p ON p.id = t.person_id
                WHERE t.first_seen BETWEEN :s AND :e AND t.camera_id IN ({cam_list})
                GROUP BY p.name ORDER BY first_seen""", s=start, e=end)
    st.dataframe(att, use_container_width=True, hide_index=True)
    allp = q("SELECT name FROM persons ORDER BY name")
    missing = sorted(set(allp["name"]) - set(att["name"]))
    st.caption(f"Enrolled but not seen today ({len(missing)}): " + ", ".join(missing))

with tab2:
    zv = q(f"""SELECT z.zone_name, z.zone_type, COALESCE(p.name, 'unknown') AS person,
                      COUNT(*) AS visits, ROUND(SUM(z.dwell_seconds)/60.0, 1) AS minutes
               FROM zone_visits z JOIN tracks t ON t.id = z.track_db_id
               LEFT JOIN persons p ON p.id = t.person_id
               WHERE z.entered_at BETWEEN :s AND :e AND z.camera_id IN ({cam_list})
               GROUP BY z.zone_name, z.zone_type, person ORDER BY minutes DESC""", s=start, e=end)
    st.dataframe(zv, use_container_width=True, hide_index=True)

with tab3:
    ev = q(f"""SELECT e.ts, e.camera_id, e.kind, e.zone_name, COALESCE(p.name, 'unknown') AS person,
                      e.details, e.image_path
               FROM events e LEFT JOIN persons p ON p.id = e.person_id
               WHERE e.ts BETWEEN :s AND :e AND e.kind = 'restricted_zone' AND e.camera_id IN ({cam_list})
               ORDER BY e.ts DESC LIMIT 200""", s=start, e=end)
    st.dataframe(ev.drop(columns=["image_path"]), use_container_width=True, hide_index=True)
    for _, r in ev.head(6).iterrows():
        if r["image_path"] and Path(r["image_path"]).exists():
            st.image(r["image_path"], caption=f"{r['ts']} {r['camera_id']} {r['zone_name']} {r['person']}", width=480)

with tab4:
    unk = q(f"""SELECT camera_id, id AS track, first_seen, match_score, face_crop FROM tracks
                WHERE person_id IS NULL AND face_crop IS NOT NULL AND first_seen BETWEEN :s AND :e
                AND camera_id IN ({cam_list}) ORDER BY first_seen DESC LIMIT 60""", s=start, e=end)
    st.caption("To teach a new person: move their crops from data/faces/unknown/ into "
               "data/faces/enroll/<Name>/ and run  python tools/enroll_faces.py")
    cols = st.columns(6)
    for i, (_, r) in enumerate(unk.iterrows()):
        if Path(r["face_crop"]).exists():
            cols[i % 6].image(r["face_crop"], caption=f"{r['camera_id']} #{r['track']} ({r['match_score']:.2f})")

with tab5:
    occ = q(f"""SELECT ts, camera_id, people FROM occupancy WHERE zone_name='__all__'
                AND ts BETWEEN :s AND :e AND camera_id IN ({cam_list}) ORDER BY ts""", s=start, e=end)
    if len(occ):
        st.line_chart(occ.pivot_table(index="ts", columns="camera_id", values="people"))
    else:
        st.info("No occupancy samples yet.")
