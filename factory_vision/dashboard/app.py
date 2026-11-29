"""Analytics dashboard.   streamlit run dashboard/app.py --server.address 127.0.0.1

Shows: people on the floor now, who was seen where and when, attendance (first/last seen per worker),
zone dwell time, restricted-zone alerts, unknown faces, occupancy over time.

SQL here runs unchanged on SQLite and PostgreSQL: every query goes through sqlalchemy.text() with
bound parameters (pandas would otherwise hand ":name" placeholders straight to the driver, which
psycopg2 does not understand), and rounding is done in pandas, not with SQL ROUND().
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import DateTime, bindparam, text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fv.config import db_url, load_settings  # noqa: E402
from fv.db import make_engine  # noqa: E402

st.set_page_config(page_title="Factory Vision", layout="wide")


@st.cache_resource
def get_engine():
    return make_engine(db_url(load_settings()))  # also creates the tables on a new database


engine = get_engine()


def q(sql: str, **params) -> pd.DataFrame:
    stmt = text(sql)
    for k, v in params.items():
        if k == "cams":
            stmt = stmt.bindparams(bindparam(k, expanding=True))
        elif isinstance(v, datetime):  # same text format SQLAlchemy used when the pipeline wrote it
            stmt = stmt.bindparams(bindparam(k, type_=DateTime()))
    with engine.connect() as conn:
        return pd.read_sql_query(stmt, conn, params=params)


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
    st.info("No data yet (or no camera selected). Start the pipeline:  python run.py")
    st.stop()

# ---- live (all timestamps are local time, written by the pipeline with datetime.now/fromtimestamp)
recent = datetime.now() - timedelta(seconds=30)
live = q("""SELECT t.camera_id, COALESCE(p.name, 'unknown') AS person, t.track_id, t.last_seen
            FROM tracks t LEFT JOIN persons p ON p.id = t.person_id
            WHERE t.last_seen >= :r AND t.camera_id IN :cams ORDER BY t.camera_id""", r=recent, cams=cam_sel)
m1, m2, m3 = st.columns(3)
m1.metric("People visible now", len(live))
m2.metric("Identified now", int((live["person"] != "unknown").sum()) if len(live) else 0)
alerts = q("""SELECT COUNT(*) AS n FROM events WHERE kind = 'restricted_zone' AND ts >= :s AND ts < :e
              AND camera_id IN :cams""", s=start, e=end, cams=cam_sel)["n"].iloc[0]
m3.metric("Restricted-zone alerts on this day", int(alerts))
st.dataframe(live, hide_index=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Attendance", "Zones", "Alerts", "Unknown faces", "Occupancy"])

with tab1:
    att = q("""SELECT p.name, MIN(t.first_seen) AS first_seen, MAX(t.last_seen) AS last_seen,
                      COUNT(DISTINCT t.camera_id) AS cameras, COUNT(*) AS sightings
               FROM tracks t JOIN persons p ON p.id = t.person_id
               WHERE t.first_seen >= :s AND t.first_seen < :e AND t.camera_id IN :cams
               GROUP BY p.name ORDER BY first_seen""", s=start, e=end, cams=cam_sel)
    st.dataframe(att, hide_index=True)
    allp = q("SELECT name FROM persons ORDER BY name")
    missing = sorted(set(allp["name"]) - set(att["name"]))
    st.caption(f"Enrolled but not seen on this day ({len(missing)}): " + ", ".join(missing))

with tab2:
    zv = q("""SELECT z.camera_id, z.zone_name, z.zone_type, COALESCE(p.name, 'unknown') AS person,
                     COUNT(*) AS visits, SUM(z.dwell_seconds) AS seconds
              FROM zone_visits z JOIN tracks t ON t.id = z.track_db_id
              LEFT JOIN persons p ON p.id = t.person_id
              WHERE z.entered_at >= :s AND z.entered_at < :e AND z.camera_id IN :cams
              GROUP BY z.camera_id, z.zone_name, z.zone_type, COALESCE(p.name, 'unknown')""",
           s=start, e=end, cams=cam_sel)
    zv["minutes"] = (zv.pop("seconds").fillna(0) / 60.0).round(1)
    st.dataframe(zv.sort_values("minutes", ascending=False), hide_index=True)
    st.caption("Visits still in progress count once the person leaves the zone.")

with tab3:
    ev = q("""SELECT e.ts, e.camera_id, e.kind, e.zone_name, COALESCE(p.name, 'unknown') AS person,
                     e.details, e.image_path
              FROM events e LEFT JOIN persons p ON p.id = e.person_id
              WHERE e.ts >= :s AND e.ts < :e AND e.kind = 'restricted_zone' AND e.camera_id IN :cams
              ORDER BY e.ts DESC LIMIT 200""", s=start, e=end, cams=cam_sel)
    st.dataframe(ev.drop(columns=["image_path"]), hide_index=True)
    for _, r in ev.head(6).iterrows():
        if r["image_path"] and Path(r["image_path"]).exists():
            st.image(r["image_path"], caption=f"{r['ts']} {r['camera_id']} {r['zone_name']} {r['person']}", width=480)

with tab4:
    unk = q("""SELECT camera_id, id AS track, first_seen, match_score, face_crop FROM tracks
               WHERE person_id IS NULL AND face_crop IS NOT NULL AND first_seen >= :s AND first_seen < :e
               AND camera_id IN :cams ORDER BY first_seen DESC LIMIT 60""", s=start, e=end, cams=cam_sel)
    st.caption("To teach a new person: move their crops from data/faces/unknown/ into "
               "data/faces/enroll/<Name>/ and run  python tools/enroll_faces.py  (the pipeline picks it up within a minute)")
    cols = st.columns(6)
    shown = 0
    for _, r in unk.iterrows():
        if Path(r["face_crop"]).exists():
            score = "" if pd.isna(r["match_score"]) else f" ({r['match_score']:.2f})"
            cols[shown % 6].image(r["face_crop"], caption=f"{r['camera_id']} #{r['track']}{score}")
            shown += 1

with tab5:
    occ = q("""SELECT ts, camera_id, people FROM occupancy WHERE zone_name = '__all__'
               AND ts >= :s AND ts < :e AND camera_id IN :cams ORDER BY ts""", s=start, e=end, cams=cam_sel)
    if len(occ):
        st.line_chart(occ.pivot_table(index="ts", columns="camera_id", values="people"))
    else:
        st.info("No occupancy samples yet.")
