import streamlit as st
import requests
import base64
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
    /* Metric Card Styling */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.05), rgba(30, 58, 138, 0.05));
        border: 1px solid rgba(220, 38, 38, 0.2);
        padding: 12px 16px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #374151;
    }
    div[data-testid="stMetricValue"] {
        color: #1e3a8a;
    }
    /* Buttons */
    button[kind="primary"] {
        background: linear-gradient(135deg, #e63946, #c1121f) !important;
        border: none !important;
        font-weight: 600 !important;
    }
    /* Header subtle accent */
    .app-header {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 4px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🩸 AI Hematology Analyzer & Voice Assistant")
st.markdown("Automated Complete Blood Count (CBC) with YOLOv11 and Interactive Clinical Voice Bot.")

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

# Sidebar Report Status Badge
current_report = st.session_state.get("current_report")
with st.sidebar:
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
    st.subheader("🧪 Manual Lab Test Entry")
    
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

    col1, col2 = st.columns(2)
    if uploaded_file is not None:
        with col1:
            st.image(uploaded_file, caption='Uploaded Image', use_container_width=True)

        if st.button("Generate Comprehensive Report", type="primary"):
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

                    response = requests.post(f"{API_URL}/analyze", files=files, data=data)
                    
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
        
        tab1, tab2 = st.tabs(["Coagulation/Hematology", "Screening/Biochemistry"])
        with tab1:
            st.write(pd.DataFrame({
                "Test": ["PT", "BT", "CT", "ESR"],
                "Result": [lab.get('pt'), lab.get('bt'), lab.get('ct'), lab.get('esr')]
            }))
        with tab2:
            st.write(pd.DataFrame({
                "Test": ["HIV 1&2", "HBsAG", "RBS", "CRP", "Ferritin", "HbA1C"],
                "Result": [lab.get('hiv'), lab.get('hbsag'), lab.get('rbs'), lab.get('crp'), lab.get('ferritin'), lab.get('hba1c')]
            }))

        st.markdown(f"**Diagnostic Analysis Summary**: `{report_to_show.get('analysis', 'Normal')}`")
        
        # Display Annotated Image if available
        if "annotated_image_base64" in report_to_show and report_to_show["annotated_image_base64"]:
            try:
                image_data = base64.b64decode(report_to_show["annotated_image_base64"])
                image = Image.open(io.BytesIO(image_data))
                st.image(image, caption="Annotated Image (YOLOv11 Detection)", use_container_width=True)
            except Exception as img_err:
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
            response = requests.get(f"{API_URL}/reports")
            if response.status_code == 200:
                reports = response.json()
                if not reports:
                    st.info("No reports found in the database. Run a new scan or load a demo report.")
                    if st.button("✨ Load Demo Blood Report into Assistant"):
                        st.session_state["current_report"] = get_demo_report()
                        st.session_state["active_page"] = "Voice Assistant"
                        st.rerun()
                else:
                    # Flatten the data for display
                    flattened = []
                    for idx, r in enumerate(reports):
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
                            "HIV": lab.get('hiv', '-'),
                            "RBS": lab.get('rbs', '-'),
                            "HbA1C": lab.get('hba1c', '-'),
                            "Analysis": r.get('analysis', 'Normal')
                        }
                        flattened.append(flat)
                        
                    df = pd.DataFrame(flattened)
                    st.dataframe(df, use_container_width=True)

                    st.subheader("Select a Historical Report for Voice Assistant Analysis")
                    patient_options = [f"{r.get('patient_name', 'Unknown')} ({r.get('timestamp', 'Scan')[:10] if isinstance(r.get('timestamp'), str) else 'Scan'})" for r in reports]
                    selected_idx = st.selectbox("Choose Report:", range(len(reports)), format_func=lambda i: patient_options[i])

                    if st.button("🎙️ Open Selected Report in Voice Assistant", type="primary"):
                        st.session_state["current_report"] = reports[selected_idx]
                        st.session_state["active_page"] = "Voice Assistant"
                        st.rerun()
            else:
                 st.error("Could not fetch reports from the database.")
        except Exception as e:
            st.error(f"Failed to connect to the backend. Error: {e}")
