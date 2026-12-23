"""
AI Hematology Voice Assistant Engine
Provides conversational chatbot intelligence, clinical report interpretation,
rule-based and LLM-powered response generation, and text-to-speech audio synthesis.
"""

import re
import os
import io
import base64
from typing import Dict, Any, Optional, List, Tuple
from gtts import gTTS

# Optional Gemini support
try:
    from google import genai
    from google.genai import types as genai_types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


def extract_numeric(val: Any) -> Optional[float]:
    """Extract the first floating number from a string or return float if numeric."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    val_str = str(val).strip()
    match = re.search(r"[-+]?(?:\d*\.\d+|\d+)", val_str)
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


def interpret_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """
    Analyzes lab tests and CBC cell counts against clinical reference ranges.
    Returns categorized findings, flags, warnings, and summary.
    """
    if not report:
        return {"has_report": False}

    patient_name = report.get("patient_name") or "Patient"
    blood_group = report.get("blood_group") or "Unknown"
    counts = report.get("counts", {})
    lab = report.get("lab_results", {})
    overall_analysis = report.get("analysis", "Normal")

    flags = []      # Critical or abnormal findings
    normals = []    # Normal findings
    not_tested = [] # Skipped tests

    # 1. CBC Interpretation (from YOLO slide counts)
    rbc_count = counts.get("RBC", 0)
    wbc_count = counts.get("WBC", 0)
    platelet_count = counts.get("Platelets", 0)

    cbc_summary = []
    if rbc_count < 10:
        flags.append({
            "parameter": "RBC (Red Blood Cells)",
            "value": f"{rbc_count} cells observed",
            "status": "Low",
            "severity": "Warning",
            "meaning": "Reduced red blood cell density may indicate anemia, blood loss, or iron deficiency."
        })
        cbc_summary.append("Low RBC count (possible anemia)")
    else:
        normals.append(f"RBC count ({rbc_count} detected) appears adequate.")
        cbc_summary.append(f"Normal RBC count ({rbc_count})")

    if wbc_count > 5:
        flags.append({
            "parameter": "WBC (White Blood Cells)",
            "value": f"{wbc_count} cells observed",
            "status": "High",
            "severity": "Warning",
            "meaning": "Elevated white blood cells (leukocytosis) typically indicates infection, acute inflammation, or immune response."
        })
        cbc_summary.append("Elevated WBC count (possible infection/inflammation)")
    elif wbc_count > 0:
        normals.append(f"WBC count ({wbc_count} detected) is within standard microscopic range.")
        cbc_summary.append(f"Normal WBC count ({wbc_count})")
    else:
        normals.append("No excess WBCs detected in sample.")

    if platelet_count > 0:
        normals.append(f"Platelets detected ({platelet_count} observed).")
    else:
        cbc_summary.append("Few/no platelets observed in slide view.")

    # 2. Coagulation & Hematology
    pt_val = extract_numeric(lab.get("pt"))
    if pt_val is not None:
        if pt_val > 13.5:
            flags.append({
                "parameter": "PT (Prothrombin Time)",
                "value": f"{lab.get('pt')}",
                "status": "Prolonged",
                "severity": "Alert",
                "meaning": f"PT is prolonged ({pt_val}s vs ref 11.0-13.5s). May suggest extrinsic clotting factor deficiency or anticoagulant effect."
            })
        elif pt_val < 11.0:
            flags.append({
                "parameter": "PT (Prothrombin Time)",
                "value": f"{lab.get('pt')}",
                "status": "Shortened",
                "severity": "Info",
                "meaning": f"PT is shortened ({pt_val}s vs ref 11.0-13.5s)."
            })
        else:
            normals.append(f"Prothrombin Time (PT: {lab.get('pt')}) is within normal limits (11-13.5s).")
    else:
        not_tested.append("PT")

    bt_val = extract_numeric(lab.get("bt"))
    if bt_val is not None:
        if bt_val > 7.0:
            flags.append({
                "parameter": "BT (Bleeding Time)",
                "value": f"{lab.get('bt')}",
                "status": "Prolonged",
                "severity": "Warning",
                "meaning": f"Bleeding Time is prolonged ({bt_val}m vs ref 2-7 min). Associated with platelet dysfunction or vascular fragility."
            })
        else:
            normals.append(f"Bleeding Time (BT: {lab.get('bt')}) is normal (2-7 min).")
    else:
        not_tested.append("BT")

    ct_val = extract_numeric(lab.get("ct"))
    if ct_val is not None:
        if ct_val > 10.0:
            flags.append({
                "parameter": "CT (Clotting Time)",
                "value": f"{lab.get('ct')}",
                "status": "Prolonged",
                "severity": "Warning",
                "meaning": f"Clotting Time is prolonged ({ct_val}m vs ref 5-10 min). Suggests delay in intrinsic coagulation pathways."
            })
        else:
            normals.append(f"Clotting Time (CT: {lab.get('ct')}) is normal (5-10 min).")
    else:
        not_tested.append("CT")

    esr_val = extract_numeric(lab.get("esr"))
    if esr_val is not None:
        if esr_val > 20.0:
            flags.append({
                "parameter": "ESR (Sedimentation Rate)",
                "value": f"{lab.get('esr')}",
                "status": "Elevated",
                "severity": "Warning",
                "meaning": f"ESR is elevated ({esr_val} mm/hr vs ref <20 mm/hr), signaling systemic inflammation, infection, or tissue stress."
            })
        else:
            normals.append(f"ESR ({lab.get('esr')}) is normal (<20 mm/hr).")
    else:
        not_tested.append("ESR")

    # 3. Viral Screening
    hiv_val = str(lab.get("hiv", "")).strip().lower()
    if "reactive" in hiv_val and "non" not in hiv_val:
        flags.append({
            "parameter": "HIV 1&2 Screen",
            "value": "Reactive",
            "status": "Reactive",
            "severity": "High Alert",
            "meaning": "HIV screen returned Reactive. Confirmatory testing (Western Blot / PCR) is urgently advised."
        })
    elif "non-reactive" in hiv_val or "negative" in hiv_val:
        normals.append("HIV 1&2 screen is Non-Reactive.")

    hbsag_val = str(lab.get("hbsag", "")).strip().lower()
    if "reactive" in hbsag_val and "non" not in hbsag_val:
        flags.append({
            "parameter": "HBsAG (Hepatitis B)",
            "value": "Reactive",
            "status": "Reactive",
            "severity": "High Alert",
            "meaning": "HBsAG is Reactive, indicating Hepatitis B viral surface antigen presence."
        })
    elif "non-reactive" in hbsag_val or "negative" in hbsag_val:
        normals.append("HBsAG screen is Non-Reactive.")

    # 4. Biochemistry
    rbs_val = extract_numeric(lab.get("rbs"))
    if rbs_val is not None:
        if rbs_val >= 200.0:
            flags.append({
                "parameter": "RBS (Random Blood Sugar)",
                "value": f"{lab.get('rbs')}",
                "status": "Elevated",
                "severity": "Alert",
                "meaning": f"RBS is significantly high ({rbs_val} mg/dL vs normal <140 mg/dL), consistent with hyperglycemia."
            })
        elif rbs_val >= 140.0:
            flags.append({
                "parameter": "RBS (Random Blood Sugar)",
                "value": f"{lab.get('rbs')}",
                "status": "Borderline High",
                "severity": "Warning",
                "meaning": f"RBS is mildly elevated ({rbs_val} mg/dL). Pre-diabetes or recent meal effect should be evaluated."
            })
        elif rbs_val < 70.0:
            flags.append({
                "parameter": "RBS (Random Blood Sugar)",
                "value": f"{lab.get('rbs')}",
                "status": "Low",
                "severity": "Alert",
                "meaning": f"RBS is hypoglycemic ({rbs_val} mg/dL < 70 mg/dL)."
            })
        else:
            normals.append(f"Random Blood Sugar ({lab.get('rbs')}) is in the optimal range (<140 mg/dL).")

    hba1c_val = extract_numeric(lab.get("hba1c"))
    if hba1c_val is not None:
        if hba1c_val >= 6.5:
            flags.append({
                "parameter": "HbA1C",
                "value": f"{lab.get('hba1c')}",
                "status": "High (Diabetic Range)",
                "severity": "Alert",
                "meaning": f"HbA1C is {hba1c_val}%, which exceeds 6.5% indicating chronic glycemic elevation over 3 months."
            })
        elif hba1c_val >= 5.7:
            flags.append({
                "parameter": "HbA1C",
                "value": f"{lab.get('hba1c')}",
                "status": "Borderline (Pre-Diabetic)",
                "severity": "Warning",
                "meaning": f"HbA1C is {hba1c_val}%, falling in pre-diabetes spectrum (5.7% - 6.4%)."
            })
        else:
            normals.append(f"HbA1C ({lab.get('hba1c')}) is normal (<5.7%).")

    crp_val = extract_numeric(lab.get("crp"))
    if crp_val is not None:
        if crp_val > 10.0:
            flags.append({
                "parameter": "CRP (C-Reactive Protein)",
                "value": f"{lab.get('crp')}",
                "status": "High",
                "severity": "Alert",
                "meaning": f"CRP is notably elevated ({crp_val} mg/L vs ref <10 mg/L), indicating active acute inflammatory response."
            })
        elif crp_val > 5.0:
            flags.append({
                "parameter": "CRP (C-Reactive Protein)",
                "value": f"{lab.get('crp')}",
                "status": "Mildly Elevated",
                "severity": "Warning",
                "meaning": f"CRP is mildly elevated ({crp_val} mg/L)."
            })
        else:
            normals.append(f"CRP ({lab.get('crp')}) is normal.")

    ferritin_val = extract_numeric(lab.get("ferritin"))
    if ferritin_val is not None:
        if ferritin_val < 20.0:
            flags.append({
                "parameter": "Serum Ferritin",
                "value": f"{lab.get('ferritin')}",
                "status": "Low",
                "severity": "Warning",
                "meaning": f"Serum ferritin is low ({ferritin_val} ng/mL vs ref 20-250 ng/mL), pointing to depleted iron reserves."
            })
        elif ferritin_val > 300.0:
            flags.append({
                "parameter": "Serum Ferritin",
                "value": f"{lab.get('ferritin')}",
                "status": "High",
                "severity": "Warning",
                "meaning": f"Serum ferritin is elevated ({ferritin_val} ng/mL), possibly due to inflammation or iron overload."
            })
        else:
            normals.append(f"Serum Ferritin ({lab.get('ferritin')}) is in the healthy range (20-250 ng/mL).")

    return {
        "has_report": True,
        "patient_name": patient_name,
        "blood_group": blood_group,
        "counts": counts,
        "lab": lab,
        "overall_analysis": overall_analysis,
        "flags": flags,
        "normals": normals,
        "not_tested": not_tested,
        "has_abnormalities": len(flags) > 0
    }


def generate_audio_script(report_info: Dict[str, Any]) -> str:
    """Creates a natural, spoken summary suitable for speech synthesis."""
    if not report_info.get("has_report"):
        return "Hello! I am your AI Hematology Voice Assistant. No report has been loaded yet. Please upload a blood slide and enter lab data to hear a personalized analysis."

    name = report_info.get("patient_name", "Patient")
    bg = report_info.get("blood_group", "Unknown")
    analysis = report_info.get("overall_analysis", "Normal")
    flags = report_info.get("flags", [])
    counts = report_info.get("counts", {})

    lines = []
    lines.append(f"Here is the report summary for {name}, blood group {bg}.")
    
    # CBC
    rbc = counts.get("RBC", 0)
    wbc = counts.get("WBC", 0)
    lines.append(f"Automated cell detection observed {rbc} red blood cells and {wbc} white blood cells.")

    if flags:
        lines.append(f"We noted {len(flags)} key parameter{'s' if len(flags) > 1 else ''} that require attention.")
        for f in flags[:3]: # top 3 for voice brevity
            lines.append(f"{f['parameter']} is {f['status']}.")
        lines.append(f"Overall diagnostic impression: {analysis}.")
        lines.append("Please share this report with your physician for confirmatory guidance.")
    else:
        lines.append(f"All recorded parameters are within expected reference ranges. Overall status is {analysis}.")

    return " ".join(lines)


def text_to_speech_audio_bytes(text: str, lang: str = "en") -> Optional[bytes]:
    """Generates MP3 audio bytes using gTTS with emoji and markdown stripped."""
    try:
        # Strip markdown syntax and emojis for clean spoken audio
        clean_text = re.sub(r"[*#_`~>\[\]\(\)]", " ", text)
        clean_text = re.sub(r"[^\x00-\x7F]+", " ", clean_text)  # Remove emojis/non-ascii
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        if not clean_text:
            return None
        # Truncate to reasonable length for TTS
        if len(clean_text) > 500:
            clean_text = clean_text[:500] + "..."
            
        tts = gTTS(text=clean_text, lang=lang, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        return fp.read()
    except Exception as e:
        print(f"TTS generation error: {e}")
        return None


def generate_gemini_reply(
    prompt: str,
    system_prompt: str,
    api_key: str
) -> Optional[str]:
    """Generates response using the Google GenAI SDK if an API key is available."""
    if not GENAI_AVAILABLE or not api_key:
        return None
    try:
        client = genai.Client(api_key=api_key)
        # Try gemini-2.5-flash or gemini-1.5-flash
        model_name = "gemini-2.5-flash"
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.6,
                max_output_tokens=750,
            )
        )
        if response and response.text:
            return response.text.strip()
    except Exception as e:
        print(f"Gemini API generation fallback due to: {e}")
        # Try gemini-1.5-flash fallback
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model="gemini-1.5-flash",
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.6,
                    max_output_tokens=750,
                )
            )
            if response and response.text:
                return response.text.strip()
        except Exception as e2:
            print(f"Gemini 1.5 fallback failed: {e2}")
    return None


def generate_rule_based_reply(query: str, report_info: Dict[str, Any]) -> str:
    """
    Comprehensive rule-based hematology and report intelligence engine.
    Handles general chat, medical definitions, reference range queries,
    and contextual analysis of the active patient report.
    """
    q = query.lower().strip()
    has_report = report_info.get("has_report", False)
    name = report_info.get("patient_name", "the patient")
    flags = report_info.get("flags", [])
    normals = report_info.get("normals", [])
    counts = report_info.get("counts", {})
    lab = report_info.get("lab", {})
    analysis = report_info.get("overall_analysis", "Normal")

    # 1. Greetings & Persona
    if re.search(r"\b(hi|hello|hey|good\s*(morning|afternoon|evening)|sup)\b", q):
        greeting = (
            f"Hello! 👋 I'm your AI Hematology Voice Assistant. "
            f"I can discuss general blood health and hematology concepts, or dive into specific lab tests. "
        )
        if has_report:
            greeting += f"\n\nI currently have the report loaded for **{name}** ({report_info.get('blood_group', 'Unknown')}). You can ask me to summarize it, explain cell counts, or check any abnormal flags!"
        else:
            greeting += "\n\nNo report is loaded right now. Feel free to ask general questions or run a scan in 'New Scan' to get a customized analysis!"
        return greeting

    if re.search(r"\b(who\s*are\s*you|what\s*(can\s*you\s*do|is\s*your\s*name))\b", q):
        return (
            "🤖 **I am your AI Hematology Assistant & Voice Bot!**\n\n"
            "Here is what I can do:\n"
            "1. **Explain Complete Blood Count (CBC)**: Red blood cells, white blood cells, and platelets.\n"
            "2. **Analyze Active Reports**: Break down manual lab tests (PT, BT, CT, ESR, RBS, CRP, Ferritin, HbA1c, Viral screens).\n"
            "3. **Spoken Voice Interaction**: Listen to your voice queries and speak responses aloud.\n"
            "4. **Clinical Context**: Flag abnormalities (anemia, infection indicators, hyperglycemia) and provide actionable lifestyle recommendations."
        )

    # 2. Report Summaries & Overview
    if re.search(r"\b(summar(y|ize)|overview|tell\s*me\s*about\s*(my|the)\s*report|breakdown|how\s*is\s*(my|the)\s*report)\b", q):
        if not has_report:
            return "⚠️ I don't see an active report yet. Please upload a blood slide and lab values on the **New Scan** page, or pick a report from **Scan History**!"

        out = [f"### 📋 Report Summary for {name} ({report_info.get('blood_group')})"]
        out.append(f"**Diagnostic Status:** `{analysis}`\n")
        out.append(f"**Automated Cell Counts:**")
        out.append(f"- 🔴 **RBC**: {counts.get('RBC', 0)} cells counted")
        out.append(f"- ⚪ **WBC**: {counts.get('WBC', 0)} cells counted")
        out.append(f"- 🟡 **Platelets**: {counts.get('Platelets', 0)} detected\n")

        if flags:
            out.append("⚠️ **Key Parameters Requiring Attention:**")
            for f in flags:
                out.append(f"- **{f['parameter']}**: {f['value']} ({f['status']}) — _{f['meaning']}_")
        else:
            out.append("✅ **All tested lab parameters and cell distributions appear within normal expected ranges.**")

        if normals:
            out.append("\n**Normal Findings:** " + "; ".join(normals[:3]))

        out.append("\n*Note: This automated summary is for informational guidance and should be verified by a qualified physician.*")
        return "\n".join(out)

    # 3. Specific Parameter Queries in the Report
    # RBC / Anemia
    if re.search(r"\b(rbc|red\s*blood\s*cell|anemi(a|c)|hemoglobin)\b", q):
        base_info = (
            "🔴 **Red Blood Cells (RBCs)** transport oxygen from the lungs to tissues throughout your body. "
            "A normal microscopic smear shows abundant, uniform biconcave discs."
        )
        if has_report:
            rbc_c = counts.get("RBC", 0)
            ferritin = lab.get("ferritin")
            status = "Low (Possible Anemia)" if rbc_c < 10 else "Adequate"
            return (
                f"{base_info}\n\n"
                f"**In {name}'s Report:**\n"
                f"- **RBC Count Detected:** {rbc_c} ({status})\n"
                f"- **Serum Ferritin:** {ferritin if ferritin else 'Not tested'}\n"
                f"- **Diagnostic Note:** "
                + ("A count below 10 in this field suggests reduced cell density consistent with anemia. Iron-rich foods (spinach, lentils, lean meats) or iron supplementation under medical advice may help." if rbc_c < 10 else "Your RBC density is in a healthy range.")
            )
        return f"{base_info}\n\nLow RBC count leads to anemia, causing fatigue, pale skin, and shortness of breath."

    # WBC / Infection
    if re.search(r"\b(wbc|white\s*blood\s*cell|leukocyt(e|osis)|infection)\b", q):
        base_info = (
            "⚪ **White Blood Cells (WBCs)** are the defense system of your body, combating infections, viruses, and pathogens."
        )
        if has_report:
            wbc_c = counts.get("WBC", 0)
            crp = lab.get("crp")
            status = "Elevated (Possible Infection/Inflammation)" if wbc_c > 5 else "Normal"
            return (
                f"{base_info}\n\n"
                f"**In {name}'s Report:**\n"
                f"- **WBC Count Detected:** {wbc_c} ({status})\n"
                f"- **C-Reactive Protein (CRP):** {crp if crp else 'Not tested'}\n"
                f"- **Diagnostic Note:** "
                + ("Elevated WBCs (leukocytosis) suggest your immune system is responding to a viral, bacterial, or inflammatory stimulus. Correlate with symptoms like fever or cough." if wbc_c > 5 else "WBC density is within standard baseline limits.")
            )
        return f"{base_info}\n\nHigh WBC count indicates infection or inflammation, while low WBC (leukopenia) may indicate immune suppression."

    # Platelets
    if re.search(r"\b(platelet|thrombocyt(e|openia)|clotting\s*cells)\b", q):
        base_info = (
            "🟡 **Platelets** are vital for hemostasis, forming clots to halt bleeding whenever blood vessels are injured."
        )
        if has_report:
            plt_c = counts.get("Platelets", 0)
            bt = lab.get("bt")
            return (
                f"{base_info}\n\n"
                f"**In {name}'s Report:**\n"
                f"- **Platelets Detected:** {plt_c}\n"
                f"- **Bleeding Time (BT):** {bt if bt else 'Not tested'}\n"
                f"- **Clinical Context:** Platelet aggregation prevents spontaneous bruising and prolonged bleeding."
            )
        return f"{base_info}\n\nNormal platelet counts range from 150,000 to 450,000 per microliter of blood."

    # Coagulation (PT, BT, CT)
    if re.search(r"\b(pt|bt|ct|prothrombin|bleeding\s*time|clotting\s*time|coagulation)\b", q):
        base_info = (
            "⏱️ **Coagulation Profile:**\n"
            "- **PT (Prothrombin Time):** Normal is 11.0 - 13.5 seconds (evaluates extrinsic pathway).\n"
            "- **BT (Bleeding Time):** Normal is 2 - 7 minutes (evaluates platelet plug formation).\n"
            "- **CT (Clotting Time):** Normal is 5 - 10 minutes (evaluates intrinsic clotting cascade)."
        )
        if has_report:
            pt = lab.get("pt")
            bt = lab.get("bt")
            ct = lab.get("ct")
            return (
                f"{base_info}\n\n"
                f"**{name}'s Coagulation Values:**\n"
                f"- **PT:** {pt if pt else 'Not tested'}\n"
                f"- **BT:** {bt if bt else 'Not tested'}\n"
                f"- **CT:** {ct if ct else 'Not tested'}\n\n"
                f"{'One or more coagulation parameters are outside typical limits, which could indicate clotting delays.' if any(f['parameter'] in ['PT (Prothrombin Time)', 'BT (Bleeding Time)', 'CT (Clotting Time)'] for f in flags) else 'All tested coagulation markers are within reassuring ranges.'}"
            )
        return base_info

    # ESR / Inflammation
    if re.search(r"\b(esr|erythrocyte\s*sedimentation|sed\s*rate)\b", q):
        base_info = (
            "🧪 **Erythrocyte Sedimentation Rate (ESR)** measures the speed at which red blood cells settle at the bottom of a test tube. "
            "Normal reference is typically < 15 mm/hr for men and < 20 mm/hr for women."
        )
        if has_report:
            esr = lab.get("esr")
            esr_num = extract_numeric(esr)
            if esr_num is not None and esr_num > 20:
                return (
                    f"{base_info}\n\n"
                    f"**{name}'s ESR is {esr} (Elevated).**\n"
                    f"An elevated ESR suggests systemic inflammation, which could stem from an infection, autoimmune condition, or tissue injury."
                )
            return f"{base_info}\n\n**{name}'s ESR is {esr if esr else 'Not tested'}**, which is within normal parameters."
        return base_info

    # Blood Sugar / RBS / HbA1c
    if re.search(r"\b(rbs|sugar|glucose|diabetes|diabetic|hba1c)\b", q):
        base_info = (
            "🩸 **Glycemic Panel Reference:**\n"
            "- **Random Blood Sugar (RBS):** Normal is < 140 mg/dL. 140-199 mg/dL indicates prediabetes/impaired glucose; >= 200 mg/dL suggests diabetes.\n"
            "- **HbA1c:** Reflects 3-month average glucose. Normal < 5.7%; Prediabetes 5.7%-6.4%; Diabetes >= 6.5%."
        )
        if has_report:
            rbs = lab.get("rbs")
            hba1c = lab.get("hba1c")
            return (
                f"{base_info}\n\n"
                f"**{name}'s Glucose Readings:**\n"
                f"- **RBS:** {rbs if rbs else 'Not tested'}\n"
                f"- **HbA1c:** {hba1c if hba1c else 'Not tested'}\n\n"
                + ("⚠️ Blood glucose or HbA1c levels are above target. Dietary carbohydrate moderation and physician consultation are recommended." if any("Sugar" in f["parameter"] or "HbA1C" in f["parameter"] for f in flags) else "Glucose metrics are in the healthy non-diabetic range.")
            )
        return base_info

    # Viral Screening (HIV, HBsAG)
    if re.search(r"\b(hiv|hbsag|hepatitis|viral)\b", q):
        base_info = (
            "🧬 **Infectious Screening:**\n"
            "- **HIV 1&2**: Screens for human immunodeficiency virus antibodies/antigens.\n"
            "- **HBsAG**: Tests for Hepatitis B surface antigen."
        )
        if has_report:
            hiv = lab.get("hiv")
            hbsag = lab.get("hbsag")
            return (
                f"{base_info}\n\n"
                f"**{name}'s Results:**\n"
                f"- **HIV 1&2:** {hiv if hiv else 'Not tested'}\n"
                f"- **HBsAG:** {hbsag if hbsag else 'Not tested'}"
            )
        return base_info

    # Advice / Recommendations
    if re.search(r"\b(advice|recommend|what\s*should\s*i\s*(do|eat|take)|diet|food|eat|nutrition|lifestyle|treatment)\b", q):
        if not has_report:
            return (
                "🥗 **General Hematology & Health Guidance:**\n"
                "- Eat an iron-rich diet: spinach, legumes, nuts, raisins, and lean proteins.\n"
                "- Pair plant iron with Vitamin C (citrus fruits, bell peppers) to boost absorption.\n"
                "- Stay well hydrated to maintain blood plasma volume.\n"
                "- Get regular physical exercise and adequate sleep.\n"
                "- Consult a physician before starting any iron or vitamin supplements."
            )
        tips = [f"🥗 **Personalized Suggestions for {name}:**"]
        if any("Anemia" in f.get("parameter", "") or "RBC" in f.get("parameter", "") for f in flags):
            tips.append("- **Boost Iron & Hemoglobin**: Increase leafy greens, lentils, dates, and iron-fortified cereals.")
        if any("WBC" in f.get("parameter", "") or "CRP" in f.get("parameter", "") for f in flags):
            tips.append("- **Manage Infection/Inflammation**: Ensure proper rest, hydration, and seek medical evaluation to address any underlying source.")
        if any("Sugar" in f.get("parameter", "") or "HbA1C" in f.get("parameter", "") for f in flags):
            tips.append("- **Glycemic Control**: Limit refined sugars, increase dietary fiber, and monitor fasting blood glucose.")
        if not flags:
            tips.append("- Keep up your current healthy lifestyle! Your profile shows balanced parameters.")
        tips.append("\n*Disclaimer: These suggestions are general lifestyle tips. Always seek professional clinical diagnosis.*")
        return "\n".join(tips)

    # General Hematology Knowledge Fallback
    if re.search(r"\b(what\s*is\s*hematology|complete\s*blood\s*count|cbc|blood\s*test)\b", q):
        return (
            "🔬 **Hematology** is the branch of medicine concerned with the study of blood, blood-forming organs, and blood disorders.\n\n"
            "A **Complete Blood Count (CBC)** is one of the most common lab tests. It evaluates:\n"
            "1. **RBCs**: Oxygen delivery\n"
            "2. **WBCs**: Infection control and immunity\n"
            "3. **Platelets**: Clotting and wound healing\n"
            "4. **Hemoglobin & Hematocrit**: Oxygen carrying protein volume."
        )

    # Conversational Fallback
    response = (
        f"I understand your query regarding '{query}'. "
    )
    if has_report:
        response += (
            f"Regarding **{name}**'s blood report, our current diagnostic observation is **{analysis}**. "
            f"You can ask me specific questions such as 'Is my RBC normal?', 'What does high ESR mean?', or 'Summarize my report'."
        )
    else:
        response += (
            "I'm here to assist with hematology topics, blood test interpretations, and cell count analyses. "
            "Upload a blood slide or ask any medical lab question to learn more!"
        )
    return response


def get_assistant_response(
    query: str,
    report: Optional[Dict[str, Any]] = None,
    gemini_api_key: Optional[str] = None
) -> Dict[str, Any]:
    """
    Main entry point for assistant conversation.
    Combines rule-based interpretation, Gemini LLM (if key provided),
    and TTS audio output.
    """
    report_info = interpret_report(report) if report else {"has_report": False}

    response_text = None

    # 1. If Gemini API key is provided, try LLM response
    if gemini_api_key:
        system_prompt = (
            "You are an empathetic, expert AI Hematology Voice Assistant. "
            "You provide clear, accurate, and easy-to-understand explanations of blood test reports and hematology topics. "
            "Always maintain a supportive, clinical yet conversational tone. "
            "If a patient report is provided, strictly ground your analysis in the specific values given. "
            "Always include a concise medical disclaimer that you are an AI assistant and clinical diagnosis requires a doctor.\n\n"
        )
        if report_info.get("has_report"):
            system_prompt += (
                f"ACTIVE PATIENT REPORT CONTEXT:\n"
                f"- Patient: {report_info.get('patient_name')}, Blood Group: {report_info.get('blood_group')}\n"
                f"- Slide Counts: RBC={report_info.get('counts', {}).get('RBC', 0)}, WBC={report_info.get('counts', {}).get('WBC', 0)}, Platelets={report_info.get('counts', {}).get('Platelets', 0)}\n"
                f"- Lab Findings: {report_info.get('lab')}\n"
                f"- Model Analysis: {report_info.get('overall_analysis')}\n"
                f"- Identified Clinical Flags: {report_info.get('flags')}\n"
                f"- Normal Findings: {report_info.get('normals')}\n"
            )
        else:
            system_prompt += "No patient report is currently loaded. Answer as a general hematology medical expert."

        response_text = generate_gemini_reply(query, system_prompt, gemini_api_key)

    # 2. Fallback to comprehensive rule-based hematology engine
    if not response_text:
        response_text = generate_rule_based_reply(query, report_info)

    # 3. Create audio script and TTS bytes
    # Keep audio script clean for voice
    spoken_text = re.sub(r"[*#_`~>\[\]\(\)]", " ", response_text)
    spoken_text = re.sub(r"\s+", " ", spoken_text).strip()
    if len(spoken_text) > 400:
        # Use first 2-3 sentences for spoken audio to prevent overly long voice reads
        sentences = re.split(r"(?<=[.!?])\s+", spoken_text)
        spoken_text = " ".join(sentences[:3])

    audio_bytes = text_to_speech_audio_bytes(spoken_text)
    audio_b64 = base64.b64encode(audio_bytes).decode("utf-8") if audio_bytes else None

    return {
        "text": response_text,
        "spoken_text": spoken_text,
        "audio_base64": audio_b64,
        "flags": report_info.get("flags", []),
        "has_report": report_info.get("has_report", False),
        "patient_name": report_info.get("patient_name")
    }
