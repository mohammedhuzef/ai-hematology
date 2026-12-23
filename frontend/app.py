import streamlit as st
import requests
import base64
import json
from PIL import Image
import io
import pandas as pd
import os
import sys

# Ensure project root is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from frontend.assistant_ui import (
    render_report_briefing_card,
    render_voice_assistant_page,
    get_demo_report,
    interpret_report
)

API_URL = "http://localhost:8001"

st.set_page_config(
    page_title="AI Hematology Analyzer & Voice Assistant",
    page_icon="🩸",
    layout="wide"
)

# Custom Styling for modern medical dashboard
st.markdown("""
<style>
    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #1e3a8a 0%, #7f1d1d 100%);
        color: #ffffff;
        padding: 20px 26px;
        border-radius: 14px;
        margin-bottom: 18px;
        box-shadow: 0 6px 20px rgba(30, 58, 138, 0.18);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 6px 0 12px 0;
        color: rgba(255, 255, 255, 0.88);
        font-size: 0.96rem;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #ffffff;
    }
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.05), rgba(30, 58, 138, 0.06));
        border: 1px solid rgba(30, 58, 138, 0.18);
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 14px rgba(30, 58, 138, 0.1);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #374151;
    }
    div[data-testid="stMetricValue"] {
        color: #1e3a8a;
    }
    /* Primary Buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #e63946, #c1121f) !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    button[kind="primary"]:hover {
        filter: brightness(1.05);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h1>🩸 AI Hematology Analyzer &amp; Voice Assistant</h1>
    <p>Automated Complete Blood Count (CBC) microscopy analysis, clinical lab profiling, and interactive voice diagnostics.</p>
    <div class="hero-badges">
        <span class="hero-badge">🔬 YOLOv11 + CV Cell Detection</span>
        <span class="hero-badge">🧪 Full Lab Panel</span>
        <span class="hero-badge">🎙️ Voice &amp; Gemini Ready</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Navigation Pages
PAGES = ["New Scan", "Voice Assistant", "Scan History"]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "New Scan"

if st.session_state["active_page"] not in PAGES:
    st.session_state["active_page"] = "New Scan"

default_index = PAGES.index(st.session_state["active_page"])

st.sidebar.title("Navigation")
selected_nav = st.sidebar.radio(
    "Select Page",
    PAGES,
    index=default_index,
    format_func=lambda x: {
        "New Scan": "🔬 New Scan & Analysis",
        "Voice Assistant": "🎙️ Voice Assistant & Mini-Bot",
        "Scan History": "📜 Scan History"
    }.get(x, x)
)

if selected_nav != st.session_state["active_page"]:
    st.session_state["active_page"] = selected_nav

# Sidebar Report Status Badge & Backend Health
current_report = st.session_state.get("current_report")
with st.sidebar:
    st.divider()
    st.markdown("### 🔌 Backend Status")
    try:
        health_resp = requests.get(f"{API_URL}/health", timeout=1.5)
        if health_resp.status_code == 200:
            h_data = health_resp.json()
            storage_mode = h_data.get("storage", "Connected")
            st.success(f"Online · {storage_mode}")
        else:
            st.warning(f"API returned {health_resp.status_code}")
    except Exception:
        st.error("Backend Offline (port 8001)")

    st.divider()
    st.markdown("### 📋 Active Report Context")
    if current_report:
        p_name = current_report.get("patient_name") or "Unnamed"
        bg = current_report.get("blood_group") or "Unknown"
        st.success(f"**Patient:** {p_name} ({bg})")
        analysis = current_report.get("analysis", "Normal")
        st.caption(f"Status: `{analysis}`")
        if st.button("🎙️ Talk to Bot About This", key="side_talk_btn", use_container_width=True):
            st.session_state["active_page"] = "Voice Assistant"
            st.rerun()
        if st.button("🗑️ Clear Active Report", key="side_clear_btn", use_container_width=True):
            st.session_state["current_report"] = None
            st.rerun()
    else:
        st.info("No active report loaded.")
        if st.button("✨ Load Demo Report", key="side_demo_btn", use_container_width=True):
            st.session_state["current_report"] = get_demo_report()
            st.rerun()

# -------------------------------------------------------------
# PAGE 1: NEW SCAN
# -------------------------------------------------------------
if st.session_state["active_page"] == "New Scan":
    st.header("Upload Microscopic Slide & Enter Lab Data")
    
    # 1. Patient Information
    with st.container(border=True):
        st.subheader("👤 Patient Information")
        c1, c2 = st.columns(2)
        patient_name = c1.text_input("Patient Name", placeholder="e.g. John Doe", value=st.session_state.get("form_patient_name", ""))
        blood_group = c2.selectbox(
            "Blood Group",
            ["Unknown", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"],
            index=["Unknown", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"].index(st.session_state.get("form_blood_group", "Unknown"))
        )

    # 2. Manual Lab Inputs (Organized by categories)
    lab_hdr, lab_btn1, lab_btn2 = st.columns([3, 1, 1])
    lab_hdr.subheader("🧪 Manual Lab Test Entry")
    if lab_btn1.button("📝 Fill Sample Values", use_container_width=True):
        st.session_state.update({
            "form_patient_name": "Alex Mercer",
            "form_blood_group": "O+",
            "form_pt": "12.4s", "form_bt": "3.2m", "form_ct": "6.5m", "form_esr": "14 mm/hr",
            "form_hiv": "Non-Reactive", "form_hbsag": "Non-Reactive",
            "form_rbs": "108 mg/dL", "form_crp": "4.2 mg/L",
            "form_ferritin": "120 ng/mL", "form_hba1c": "5.4%"
        })
        st.rerun()
    if lab_btn2.button("🧹 Clear Form", use_container_width=True):
        for k in ["form_patient_name", "form_pt", "form_bt", "form_ct", "form_esr", "form_rbs", "form_crp", "form_ferritin", "form_hba1c"]:
            st.session_state[k] = ""
        st.session_state["form_blood_group"] = "Unknown"
        st.session_state["form_hiv"] = "Not Tested"
        st.session_state["form_hbsag"] = "Not Tested"
        st.rerun()
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        with st.expander("⏱️ Coagulation & Hematology", expanded=True):
            pt = st.text_input("Prothrombin Time (PT)", placeholder="e.g. 12.5s", value=st.session_state.get("form_pt", ""))
            bt = st.text_input("Bleeding Time (BT)", placeholder="e.g. 3m", value=st.session_state.get("form_bt", ""))
            ct = st.text_input("Clotting Time (CT)", placeholder="e.g. 6m", value=st.session_state.get("form_ct", ""))
            esr = st.text_input("ESR", placeholder="e.g. 15 mm/hr", value=st.session_state.get("form_esr", ""))

    with col_b:
        with st.expander("🧬 Screening & Biochemistry", expanded=True):
            hiv = st.selectbox("HIV 1&2", ["Not Tested", "Non-Reactive", "Reactive"], index=["Not Tested", "Non-Reactive", "Reactive"].index(st.session_state.get("form_hiv", "Not Tested")))
            hbsag = st.selectbox("HBsAG", ["Not Tested", "Non-Reactive", "Reactive"], index=["Not Tested", "Non-Reactive", "Reactive"].index(st.session_state.get("form_hbsag", "Not Tested")))
            rbs = st.text_input("Random Blood Sugar (RBS)", placeholder="e.g. 110 mg/dL", value=st.session_state.get("form_rbs", ""))
            crp = st.text_input("CRP", placeholder="e.g. 5 mg/L", value=st.session_state.get("form_crp", ""))
            ferritin = st.text_input("Serum Ferritin", placeholder="e.g. 150 ng/mL", value=st.session_state.get("form_ferritin", ""))
            hba1c = st.text_input("HbA1C", placeholder="e.g. 5.7%", value=st.session_state.get("form_hba1c", ""))

    # 3. Slide Upload
    st.subheader("🔬 Microscopy (Automated CBC)")
    uploaded_file = st.file_uploader("Choose a blood slide image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.image(uploaded_file, caption='Uploaded Blood Slide Preview', use_container_width=True)
        with col2:
            with st.container(border=True):
                st.markdown("#### Ready for Analysis")
                st.markdown(f"- **File:** `{uploaded_file.name}` ({uploaded_file.size / 1024:.1f} KB)")
                st.markdown(f"- **Patient:** `{patient_name or 'Unnamed Patient'}` (`{blood_group}`)")
                st.markdown("- **Pipeline:** YOLOv11 / OpenCV Blood Cell Detector + Lab Reference Check")
                run_clicked = st.button("🚀 Generate Comprehensive Report", type="primary", use_container_width=True)

        if run_clicked:
            with st.spinner("Processing image and compiling report..."):
                try:
                    # Construct Form Data
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    data = {
                        "patient_name": patient_name,
                        "blood_group": blood_group,
                        "pt": pt, "bt": bt, "ct": ct,
                        "hiv": hiv, "hbsag": hbsag,
                        "rbs": rbs, "crp": crp, "ferritin": ferritin,
                        "hba1c": hba1c, "esr": esr
                    }

                    # Preserve form inputs in session state
                    st.session_state["form_patient_name"] = patient_name
                    st.session_state["form_blood_group"] = blood_group
                    st.session_state["form_pt"] = pt
                    st.session_state["form_bt"] = bt
                    st.session_state["form_ct"] = ct
                    st.session_state["form_esr"] = esr
                    st.session_state["form_hiv"] = hiv
                    st.session_state["form_hbsag"] = hbsag
                    st.session_state["form_rbs"] = rbs
                    st.session_state["form_crp"] = crp
                    st.session_state["form_ferritin"] = ferritin
                    st.session_state["form_hba1c"] = hba1c

                    response = requests.post(f"{API_URL}/analyze", files=files, data=data, timeout=60)
                    
                    if response.status_code == 200:
                        report_data = response.json()
                        st.session_state["current_report"] = report_data
                        st.success("Analysis and Report Generation Complete!")
                        st.rerun()
                    else:
                        st.error(f"Error from API: {response.text}")
                except Exception as e:
                    st.error(f"Failed to connect to the backend server. Error: {e}")

    # Display Report if available in session state
    report_to_show = st.session_state.get("current_report")
    if report_to_show:
        st.divider()
        rep_name = report_to_show.get('patient_name') or 'Unnamed Patient'
        rep_bg = report_to_show.get('blood_group') or 'Unknown'
        st.header(f"🩸 Comprehensive Blood Report: {rep_name} ({rep_bg})")
        
        # Automated CBC Metrics
        st.subheader("🔬 Automated Cell Count (CBC)")
        counts = report_to_show.get("counts", {})
        m_cols = st.columns(max(1, len(counts) if counts else 3))
        if not counts:
            st.info("No cells detected in this image.")
        else:
            for i, (cell_type, count) in enumerate(counts.items()):
                m_cols[i % len(m_cols)].metric(label=f"{cell_type} Count", value=count)
        
        # Manual Lab Results
        st.subheader("📋 Laboratory Findings")
        lab = report_to_show.get("lab_results", {})

        def _fmt_val(val):
            return val if val and str(val).strip() else "Not Tested"

        tab1, tab2 = st.tabs(["Coagulation / Hematology", "Screening / Biochemistry"])
        with tab1:
            st.dataframe(pd.DataFrame({
                "Test": ["Prothrombin Time (PT)", "Bleeding Time (BT)", "Clotting Time (CT)", "ESR"],
                "Result": [_fmt_val(lab.get('pt')), _fmt_val(lab.get('bt')), _fmt_val(lab.get('ct')), _fmt_val(lab.get('esr'))],
                "Reference Range": ["11.0 - 13.5 s", "2 - 7 min", "5 - 10 min", "< 20 mm/hr"]
            }), use_container_width=True, hide_index=True)
        with tab2:
            st.dataframe(pd.DataFrame({
                "Test": ["HIV 1&2", "HBsAG", "Random Blood Sugar (RBS)", "CRP", "Serum Ferritin", "HbA1C"],
                "Result": [_fmt_val(lab.get('hiv')), _fmt_val(lab.get('hbsag')), _fmt_val(lab.get('rbs')), _fmt_val(lab.get('crp')), _fmt_val(lab.get('ferritin')), _fmt_val(lab.get('hba1c'))],
                "Reference Range": ["Non-Reactive", "Non-Reactive", "< 140 mg/dL", "< 10 mg/L", "20 - 250 ng/mL", "< 5.7%"]
            }), use_container_width=True, hide_index=True)

        analysis_summary = report_to_show.get('analysis', 'Normal')
        if analysis_summary == "Normal":
            st.success(f"**Diagnostic Analysis Summary:** {analysis_summary}")
        else:
            st.warning(f"**Diagnostic Analysis Summary:** {analysis_summary}")

        # Clinical Reference Flags + Report Export
        interpreted = interpret_report(report_to_show)
        clinical_flags = interpreted.get("flags", [])
        if clinical_flags:
            with st.expander(f"⚠️ Clinical Reference Flags ({len(clinical_flags)} detected)", expanded=True):
                for flag in clinical_flags:
                    icon = "🚨" if flag.get("severity") == "High Alert" else "⚠️"
                    st.markdown(f"{icon} **{flag.get('parameter')}** — `{flag.get('value')}` (*{flag.get('status')}*): {flag.get('meaning')}")

        export_payload = {k: v for k, v in report_to_show.items() if k != "annotated_image_base64"}
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in rep_name)
        st.download_button(
            label="📥 Download Report (JSON)",
            data=json.dumps(export_payload, indent=2, default=str),
            file_name=f"hematology_report_{safe_name}.json",
            mime="application/json"
        )
        
        # Display Annotated Image if available
        if "annotated_image_base64" in report_to_show and report_to_show["annotated_image_base64"]:
            try:
                image_data = base64.b64decode(report_to_show["annotated_image_base64"])
                image = Image.open(io.BytesIO(image_data))
                with st.container(border=True):
                    st.subheader("🎯 Annotated Blood Slide Detection")
                    st.caption("Legend: 🔴 RBC | 🔵 WBC | 🟡 Platelets")
                    st.image(image, caption="Annotated Image (YOLOv11 / CV Detection)", use_container_width=True)
            except Exception:
                pass
        
        if "db_warning" in report_to_show:
            st.warning(report_to_show["db_warning"])

        # --- VOICE ASSISTANT REPORT BRIEFING & MINI-BOT ---
        st.write("")
        render_report_briefing_card(report_to_show)

# -------------------------------------------------------------
# PAGE 2: VOICE ASSISTANT & CHATBOT
# -------------------------------------------------------------
elif st.session_state["active_page"] == "Voice Assistant":
    render_voice_assistant_page(API_URL)

# -------------------------------------------------------------
# PAGE 3: SCAN HISTORY
# -------------------------------------------------------------
elif st.session_state["active_page"] == "Scan History":
    st.header("Previous Scan Reports")
    
    with st.spinner("Fetching historical reports..."):
        try:
            response = requests.get(f"{API_URL}/reports", timeout=10)
            if response.status_code == 200:
                reports = response.json()
                if not reports:
                    st.info("No reports found in the database. Run a new scan or load a demo report.")
                    if st.button("✨ Load Demo Blood Report into Assistant"):
                        st.session_state["current_report"] = get_demo_report()
                        st.session_state["active_page"] = "Voice Assistant"
                        st.rerun()
                else:
                    # Summary KPIs and Filters
                    total_scans = len(reports)
                    normal_scans = sum(1 for r in reports if r.get("analysis", "Normal") == "Normal")
                    flagged_scans = total_scans - normal_scans

                    k1, k2, k3 = st.columns(3)
                    k1.metric("Total Scans", total_scans)
                    k2.metric("Normal Scans", normal_scans)
                    k3.metric("Flagged / Abnormal", flagged_scans)

                    f1, f2 = st.columns([2, 1])
                    search_query = f1.text_input("🔍 Search by Patient Name or Analysis", placeholder="Type name or finding...")
                    bg_filter = f2.selectbox("Filter Blood Group", ["All", "A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-", "Unknown"])

                    filtered_reports = [
                        r for r in reports
                        if (not search_query or search_query.lower() in str(r.get("patient_name", "")).lower() or search_query.lower() in str(r.get("analysis", "")).lower())
                        and (bg_filter == "All" or r.get("blood_group", "Unknown") == bg_filter)
                    ]

                    if not filtered_reports:
                        st.info("No reports match the current filter.")
                    else:
                        # Flatten the data for display
                        flattened = []
                        for idx, r in enumerate(filtered_reports):
                            lab = r.get('lab_results', {})
                            ts = str(r.get('timestamp', ''))
                            clean_date = ts[:19].replace('T', ' ') if ts else 'Unknown'
                            flat = {
                                "ID": str(r.get('_id', str(idx)))[:8],
                                "Date": clean_date,
                                "Patient": r.get('patient_name', 'Unknown'),
                                "Blood Group": r.get('blood_group', 'Unknown'),
                                "RBC": r.get('counts', {}).get('RBC', 0),
                                "WBC": r.get('counts', {}).get('WBC', 0),
                                "Platelets": r.get('counts', {}).get('Platelets', 0),
                                "HIV": lab.get('hiv') or '-',
                                "RBS": lab.get('rbs') or '-',
                                "HbA1C": lab.get('hba1c') or '-',
                                "Analysis": r.get('analysis', 'Normal')
                            }
                            flattened.append(flat)

                        df = pd.DataFrame(flattened)
                        st.dataframe(df, use_container_width=True, hide_index=True)

                        st.subheader("Select a Historical Report for Voice Assistant Analysis")
                        patient_options = [f"{r.get('patient_name', 'Unknown')} ({r.get('timestamp', 'Scan')[:10] if isinstance(r.get('timestamp'), str) else 'Scan'})" for r in filtered_reports]
                        selected_idx = st.selectbox("Choose Report:", range(len(filtered_reports)), format_func=lambda i: patient_options[i])

                        if st.button("🎙️ Open Selected Report in Voice Assistant", type="primary"):
                            st.session_state["current_report"] = filtered_reports[selected_idx]
                            st.session_state["active_page"] = "Voice Assistant"
                            st.rerun()
            else:
                 st.error("Could not fetch reports from the database.")
        except Exception as e:
            st.error(f"Failed to connect to the backend. Error: {e}")
