"""
AI Hematology Voice Assistant UI Components & Chatbot Helper
Provides interactive Web Speech recognition/synthesis components,
audio transcription, report briefing cards, and the full voice assistant chat experience.
"""

import streamlit as st
import streamlit.components.v1 as components
import json
import base64
import io
import re
from typing import Dict, Any, Optional, List

from backend.assistant_engine import (
    get_assistant_response,
    interpret_report,
    generate_audio_script,
    text_to_speech_audio_bytes,
)


def get_demo_report() -> Dict[str, Any]:
    """Generates a realistic sample hematology report for quick demonstration."""
    return {
        "patient_name": "Sarah Connor",
        "blood_group": "B+",
        "counts": {
            "RBC": 7,       # Low in field -> Anemia flag
            "WBC": 8,       # High in field -> Infection/inflammation flag
            "Platelets": 4
        },
        "lab_results": {
            "pt": "12.2s",
            "bt": "3.5m",
            "ct": "6.0m",
            "esr": "28 mm/hr",   # High -> Inflammation flag
            "hiv": "Non-Reactive",
            "hbsag": "Non-Reactive",
            "rbs": "168 mg/dL",  # High -> Pre-diabetic flag
            "crp": "14 mg/L",    # High -> Inflammation flag
            "ferritin": "14 ng/mL", # Low -> Iron deficiency flag
            "hba1c": "6.2%"      # Borderline pre-diabetic
        },
        "analysis": "Possible Anemia & Systemic Inflammation (Low RBC, Elevated WBC, High ESR)",
        "timestamp": "2026-09-27 18:30:00"
    }


def transcribe_audio_file(audio_file) -> Optional[str]:
    """Transcribes an uploaded or recorded audio file using SpeechRecognition."""
    if not audio_file:
        return None
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_file) as source:
            audio_data = r.record(source)
            text = r.recognize_google(audio_data)
            return text.strip()
    except Exception as e:
        print(f"Speech recognition error: {e}")
        return None


def render_web_speech_widget(spoken_text_to_play: Optional[str] = None):
    """
    Renders an HTML5 / Web Speech API widget with real-time Speech-to-Text (Microphone)
    and optional Text-to-Speech (browser voice synthesis).
    """
    escaped_speech = ""
    if spoken_text_to_play:
        escaped_speech = json.dumps(spoken_text_to_play)

    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <style>
        * {{
          box-sizing: border-box;
          font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        body {{
          margin: 0;
          padding: 8px;
          background: transparent;
        }}
        .voice-card {{
          background: linear-gradient(135deg, rgba(220, 38, 38, 0.08), rgba(30, 58, 138, 0.08));
          border: 1px solid rgba(220, 38, 38, 0.25);
          border-radius: 12px;
          padding: 14px 18px;
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 12px;
        }}
        .voice-controls {{
          display: flex;
          align-items: center;
          gap: 12px;
        }}
        .mic-btn {{
          background: linear-gradient(135deg, #e63946, #c1121f);
          color: white;
          border: none;
          border-radius: 50px;
          padding: 10px 18px;
          font-size: 14px;
          font-weight: 600;
          cursor: pointer;
          display: inline-flex;
          align-items: center;
          gap: 8px;
          transition: all 0.2s ease;
          box-shadow: 0 4px 12px rgba(230, 57, 70, 0.35);
        }}
        .mic-btn:hover {{
          transform: translateY(-1px);
          box-shadow: 0 6px 16px rgba(230, 57, 70, 0.5);
        }}
        .mic-btn.listening {{
          background: linear-gradient(135deg, #2a9d8f, #264653);
          animation: pulse 1.4s infinite;
        }}
        @keyframes pulse {{
          0% {{ box-shadow: 0 0 0 0 rgba(42, 157, 143, 0.7); }}
          70% {{ box-shadow: 0 0 0 14px rgba(42, 157, 143, 0); }}
          100% {{ box-shadow: 0 0 0 0 rgba(42, 157, 143, 0); }}
        }}
        .status-badge {{
          font-size: 13px;
          color: #4b5563;
          display: inline-flex;
          align-items: center;
          gap: 6px;
        }}
        .tts-btn {{
          background: rgba(30, 58, 138, 0.1);
          border: 1px solid rgba(30, 58, 138, 0.3);
          color: #1e3a8a;
          border-radius: 20px;
          padding: 6px 14px;
          font-size: 12px;
          font-weight: 600;
          cursor: pointer;
          transition: background 0.2s;
        }}
        .tts-btn:hover {{
          background: rgba(30, 58, 138, 0.2);
        }}
        .transcript-preview {{
          width: 100%;
          font-size: 13px;
          color: #1f2937;
          background: rgba(255, 255, 255, 0.8);
          border: 1px dashed rgba(220, 38, 38, 0.3);
          border-radius: 8px;
          padding: 8px 12px;
          display: none;
        }}
      </style>
    </head>
    <body>
      <div class="voice-card">
        <div class="voice-controls">
          <button id="micBtn" class="mic-btn" onclick="toggleListening()">
            <span id="micIcon">🎙️</span>
            <span id="micText">Speak to Assistant</span>
          </button>
          <span id="statusText" class="status-badge">Web Speech Ready</span>
        </div>
        <div>
          <button class="tts-btn" onclick="stopSpeaking()">⏹️ Stop Voice</button>
        </div>
        <div id="transcriptBox" class="transcript-preview"></div>
      </div>

      <script>
        let recognition = null;
        let isListening = false;
        const micBtn = document.getElementById('micBtn');
        const micText = document.getElementById('micText');
        const statusText = document.getElementById('statusText');
        const transcriptBox = document.getElementById('transcriptBox');

        // Check Web Speech API support
        const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

        if (SpeechRecognition) {{
          recognition = new SpeechRecognition();
          recognition.continuous = false;
          recognition.interimResults = true;
          recognition.lang = 'en-US';

          recognition.onstart = () => {{
            isListening = true;
            micBtn.classList.add('listening');
            micText.innerText = "Listening... Speak now";
            statusText.innerText = "Listening to your voice...";
            transcriptBox.style.display = 'block';
            transcriptBox.innerText = "Listening...";
          }};

          recognition.onresult = (event) => {{
            let current = event.resultIndex;
            let transcript = event.results[current][0].transcript;
            transcriptBox.innerText = '🗣️ "' + transcript + '"';

            if (event.results[current].isFinal) {{
              statusText.innerText = "Understood: " + transcript;
              // Pass into parent Streamlit chat input if accessible
              try {{
                const chatInput = window.parent.document.querySelector('textarea[data-testid="stChatInputTextArea"]');
                if (chatInput) {{
                  chatInput.value = transcript;
                  chatInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                  const sendBtn = window.parent.document.querySelector('button[data-testid="stChatInputSubmitButton"]');
                  if (sendBtn) {{
                    setTimeout(() => sendBtn.click(), 300);
                  }}
                }}
              }} catch (e) {{
                console.log("Could not auto-submit to chat input:", e);
              }}
            }}
          }};

          recognition.onerror = (event) => {{
            console.error("Speech recognition error:", event.error);
            isListening = false;
            micBtn.classList.remove('listening');
            micText.innerText = "Speak to Assistant";
            statusText.innerText = "Mic error: " + event.error;
          }};

          recognition.onend = () => {{
            isListening = false;
            micBtn.classList.remove('listening');
            micText.innerText = "Speak to Assistant";
            statusText.innerText = "Speech complete.";
          }};
        }} else {{
          statusText.innerText = "Web Speech not supported in this browser. Use text or audio recorder below.";
        }}

        function toggleListening() {{
          if (!recognition) {{
            alert("Web Speech API is not supported in this browser. Please use Chrome, Edge, or Safari.");
            return;
          }}
          if (isListening) {{
            recognition.stop();
          }} else {{
            recognition.start();
          }}
        }}

        function stopSpeaking() {{
          if ('speechSynthesis' in window) {{
            window.speechSynthesis.cancel();
          }}
        }}

        // Text-to-speech for auto-speaking response
        const autoSpeechText = {escaped_speech};
        if (autoSpeechText && 'speechSynthesis' in window) {{
          window.speechSynthesis.cancel(); // Stop prior speech
          const utterance = new SpeechSynthesisUtterance(autoSpeechText);
          utterance.rate = 1.0;
          utterance.pitch = 1.0;
          utterance.lang = 'en-US';
          window.speechSynthesis.speak(utterance);
        }}
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=125)


def render_report_briefing_card(report_data: Dict[str, Any]):
    """
    Renders an in-line AI Voice Assistant Mini-Bot card directly under
    the freshly generated report on the 'New Scan' page.
    """
    with st.container(border=True):
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
                <span style="font-size: 24px;">🎙️</span>
                <h3 style="margin: 0; color: #1e3a8a;">AI Voice Assistant Report Briefing</h3>
            </div>
            <p style="margin: 0 0 12px 0; color: #4b5563; font-size: 14px;">
                Listen to an executive voice summary of this report or ask the mini-bot questions below.
            </p>
            """,
            unsafe_allow_html=True
        )

        col_audio, col_action = st.columns([3, 1])

        # Generate audio briefing
        interpretation = interpret_report(report_data)
        script = generate_audio_script(interpretation)

        with col_audio:
            st.markdown(f"**🔊 Spoken Audio Briefing:** _{script}_")
            audio_bytes = text_to_speech_audio_bytes(script)
            if audio_bytes:
                st.audio(audio_bytes, format="audio/mp3")

        with col_action:
            if st.button("💬 Open Voice Chatbot", key="open_chat_from_report", type="primary", use_container_width=True):
                st.session_state["active_page"] = "Voice Assistant"
                st.rerun()

        # Quick question chips for this report
        st.markdown("##### 💬 Instant Questions About This Report:")
        q_cols = st.columns(3)

        quick_questions = [
            ("📋 Summarize in plain English", "Summarize this report in plain English"),
            ("🔴 Explain RBC & Anemia", "Explain my RBC count and anemia status"),
            ("⚪ Explain WBC & Infection", "Explain my WBC count and infection status"),
            ("⏱️ Check Clotting (PT, BT, CT)", "Are my PT, BT, and CT coagulation tests normal?"),
            ("🍬 Check Blood Sugar & HbA1c", "What does my blood sugar (RBS) and HbA1c indicate?"),
            ("🥗 Lifestyle & Diet Advice", "What diet or lifestyle advice do you recommend for this report?")
        ]

        for i, (label, query) in enumerate(quick_questions):
            col = q_cols[i % 3]
            if col.button(label, key=f"quick_q_{i}", use_container_width=True):
                handle_user_query(query, report_data)
                st.session_state["active_page"] = "Voice Assistant"
                st.rerun()


def handle_user_query(query: str, report: Optional[Dict[str, Any]] = None):
    """Processes a user query, invokes the assistant engine, and updates session chat history."""
    if not query or not query.strip():
        return

    # Add user message
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    st.session_state["chat_messages"].append({
        "role": "user",
        "content": query.strip()
    })

    # Retrieve optional Gemini key
    gemini_key = st.session_state.get("gemini_api_key")

    # Generate assistant reply
    with st.spinner("Assistant is analyzing..."):
        res = get_assistant_response(
            query=query,
            report=report,
            gemini_api_key=gemini_key
        )

    # Save assistant response
    st.session_state["chat_messages"].append({
        "role": "assistant",
        "content": res.get("text", ""),
        "spoken_text": res.get("spoken_text", ""),
        "audio_base64": res.get("audio_base64"),
        "flags": res.get("flags", [])
    })

    # Trigger auto-speech if enabled
    if st.session_state.get("auto_speak", True):
        st.session_state["latest_speech"] = res.get("spoken_text", "")


def render_voice_assistant_page(api_url: str):
    """
    Renders the full-featured Voice Assistant & Mini-Bot Page:
    - Normal conversational chatbot
    - Report-aware mini-bot
    - Web Speech API voice interaction (Microphone + Speech Synthesis)
    - Native Streamlit audio recording (`st.audio_input`)
    - Comprehensive clinical reasoning
    """
    st.header("🎙️ AI Hematology Voice Assistant & Report Bot")
    st.markdown(
        "Chat by voice or text. Ask general questions about hematology or get a complete breakdown of your blood report."
    )

    # Ensure chat messages state
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "👋 **Hello! I am your AI Hematology Voice Assistant.**\n\n"
                    "I can chat with you about blood health, explain Complete Blood Count (CBC) tests, "
                    "or give you an in-depth breakdown of your uploaded blood report!\n\n"
                    "You can talk to me using the **Microphone button**, record audio, or type in the chat box below."
                ),
                "spoken_text": "Hello! I am your AI Hematology Voice Assistant. How can I help you today?",
                "flags": []
            }
        ]

    # --- 1. Active Report Context Card ---
    current_report = st.session_state.get("current_report")

    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 2, 2])
        with c1:
            if current_report:
                p_name = current_report.get("patient_name") or "Unnamed Patient"
                bg = current_report.get("blood_group") or "Unknown"
                st.markdown(f"**📑 Active Report:** `{p_name}` | **Blood Group:** `{bg}`")
                analysis_text = current_report.get("analysis", "Normal")
                st.caption(f"Status: **{analysis_text}**")
            else:
                st.markdown("**📑 Active Report:** `None loaded`")
                st.caption("Chatting as general hematology assistant.")

        with c2:
            if current_report:
                counts = current_report.get("counts", {})
                rbc = counts.get("RBC", 0)
                wbc = counts.get("WBC", 0)
                plt = counts.get("Platelets", 0)
                st.markdown(f"🔴 RBC: `{rbc}` | ⚪ WBC: `{wbc}` | 🟡 Plt: `{plt}`")
                rep_info = interpret_report(current_report)
                flag_count = len(rep_info.get("flags", []))
                if flag_count > 0:
                    st.caption(f"⚠️ {flag_count} clinical flag(s) detected")
                else:
                    st.caption("✅ All tested parameters within range")
            else:
                if st.button("✨ Load Demo Blood Report", key="load_demo_btn", help="Loads a comprehensive test report with anemia and inflammation"):
                    st.session_state["current_report"] = get_demo_report()
                    st.success("Loaded Demo Blood Report!")
                    st.rerun()

        with c3:
            if current_report:
                if st.button("🔊 Speak Report Summary", key="speak_summary_btn", use_container_width=True):
                    handle_user_query("Summarize my report", current_report)
                    st.rerun()
                if st.button("❌ Clear Report Context", key="clear_report_btn", use_container_width=True):
                    st.session_state["current_report"] = None
                    st.info("Report context cleared. Now chatting generally.")
                    st.rerun()
            else:
                st.info("Upload in 'New Scan' to load your report.")

    # --- 2. Voice Controls & Settings ---
    col_settings, col_voice_widget = st.columns([1, 2])
    with col_settings:
        auto_speak = st.checkbox("🔊 Auto-speak assistant replies", value=st.session_state.get("auto_speak", True))
        st.session_state["auto_speak"] = auto_speak

        with st.expander("⚙️ Assistant Settings"):
            gemini_key_input = st.text_input(
                "Gemini API Key (Optional)",
                value=st.session_state.get("gemini_api_key", ""),
                type="password",
                help="Enter a Google Gemini API key to enable Google GenAI LLM. Defaults to the built-in clinical intelligence engine if left blank."
            )
            if gemini_key_input != st.session_state.get("gemini_api_key", ""):
                st.session_state["gemini_api_key"] = gemini_key_input

            if st.button("🗑️ Clear Chat History", key="clear_chat_btn"):
                st.session_state["chat_messages"] = []
                st.rerun()

    with col_voice_widget:
        # Render HTML5 Web Speech API Microphone & Speech Player
        latest_speech = st.session_state.pop("latest_speech", None) if auto_speak else None
        render_web_speech_widget(latest_speech)

    # --- 3. Optional Streamlit Native Audio Recorder ---
    with st.expander("🎙️ Alternative Voice Recording (Audio File Upload / Record)"):
        recorded_audio = st.audio_input("Record voice question:")
        if recorded_audio is not None:
            # Check if this audio was already processed
            audio_hash = f"rec_{recorded_audio.size}"
            if st.session_state.get("last_processed_audio") != audio_hash:
                st.session_state["last_processed_audio"] = audio_hash
                with st.spinner("Transcribing your voice..."):
                    transcription = transcribe_audio_file(recorded_audio)
                    if transcription:
                        st.success(f"Recognized: \"{transcription}\"")
                        handle_user_query(transcription, current_report)
                        st.rerun()
                    else:
                        st.warning("Could not transcribe audio. Please speak clearly or type below.")

    # --- 4. Chat Messages History ---
    st.divider()

    for msg_idx, msg in enumerate(st.session_state["chat_messages"]):
        role = msg["role"]
        avatar = "👤" if role == "user" else "🩺"
        with st.chat_message(role, avatar=avatar):
            st.markdown(msg["content"])

            # Highlight flags if present
            flags = msg.get("flags", [])
            if flags and role == "assistant":
                for f in flags:
                    severity = f.get("severity", "Warning")
                    icon = "⚠️" if severity != "High Alert" else "🚨"
                    st.warning(f"{icon} **{f.get('parameter')}**: {f.get('value')} ({f.get('status')}) — {f.get('meaning')}")

            # Audio Player for assistant messages
            audio_b64 = msg.get("audio_base64")
            if audio_b64 and role == "assistant":
                try:
                    audio_bytes = base64.b64decode(audio_b64)
                    st.audio(audio_bytes, format="audio/mp3")
                except Exception:
                    pass

    # --- 5. Quick Suggestion Prompt Chips ---
    st.markdown("##### 💡 Suggested Questions:")
    if current_report:
        prompt_chips = [
            "📋 Summarize my report",
            "🔴 Explain my RBC count",
            "⚪ Explain my WBC count",
            "⏱️ Check my PT, BT, and CT tests",
            "🍬 What does my blood sugar mean?",
            "🥗 Recommend a diet plan for my report"
        ]
    else:
        prompt_chips = [
            "🔬 What is Complete Blood Count (CBC)?",
            "🔴 What causes low RBC and anemia?",
            "⚪ Why would WBC count be high?",
            "⏱️ What are normal PT and clotting times?",
            "✨ Load Demo Blood Report"
        ]

    chip_cols = st.columns(3)
    for i, chip_text in enumerate(prompt_chips):
        if chip_cols[i % 3].button(chip_text, key=f"chip_{i}", use_container_width=True):
            if chip_text == "✨ Load Demo Blood Report":
                st.session_state["current_report"] = get_demo_report()
                st.rerun()
            else:
                handle_user_query(chip_text, current_report)
                st.rerun()

    # --- 6. Chat Input ---
    user_query = st.chat_input("Ask a question about your report or hematology (e.g. 'What is my RBC count?' or 'Summarize my report')...")
    if user_query:
        handle_user_query(user_query, current_report)
        st.rerun()
