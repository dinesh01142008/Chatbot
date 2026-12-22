import html
import inspect
import io
import os
import time
import uuid
from datetime import datetime
from typing import Dict, List
import plotly.graph_objects as go
import streamlit as st

from gemini_engine import (
    MODE_LABELS,
    get_api_key,
    stream_reply_fast,
    transcribe_voice_for_chat,
    translate_or_transcribe_voice,
)

st.set_page_config(
    page_title="Dinesh AI — Executive Intelligence Console",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_TOKEN_LIMIT = 1_000_000

PAGE_OPTIONS = ["Conversation", "Speech Intelligence", "Telemetry & Quotas"]
LEGACY_PAGE_MAP = {
    "Chat": "Conversation",
    "Voice Translator": "Speech Intelligence",
    "Usage & Limits": "Telemetry & Quotas",
}

MODE_KEYS = ["Auto", "Everyday Help", "Deeper Analysis"]
VOICE_TASKS = {
    "Translate to Target Language": "translate",
    "Answer My Spoken Question": "answer",
}


def load_styles(path: str = "theme_styles.css") -> None:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


load_styles()


def init_state() -> None:
    if "chats" not in st.session_state or not st.session_state.chats:
        first_id = f"chat-{uuid.uuid4().hex[:6]}"
        st.session_state.chats = {
            first_id: {
                "title": "Untitled Session",
                "created_at": datetime.now().strftime("%H:%M"),
                "messages": [],
            }
        }
        st.session_state.active_chat_id = first_id
    elif st.session_state.get("active_chat_id") not in st.session_state.chats:
        st.session_state.active_chat_id = next(iter(st.session_state.chats.keys()))

    if "selected_mode" not in st.session_state or st.session_state.selected_mode not in MODE_KEYS:
        st.session_state.selected_mode = "Auto"

    current_page = st.session_state.get("active_page", "Conversation")
    if current_page in LEGACY_PAGE_MAP:
        current_page = LEGACY_PAGE_MAP[current_page]
    if current_page not in PAGE_OPTIONS:
        current_page = "Conversation"
    st.session_state.active_page = current_page

    st.session_state.setdefault("usage_log", [])
    st.session_state.setdefault("last_latency_ms", None)
    st.session_state.setdefault("last_route", "Standby")
    st.session_state.setdefault("is_processing", False)
    st.session_state.setdefault("pending_prompt", None)
    st.session_state.setdefault("draft_chat_prompt", None)
    st.session_state.setdefault("voice_draft_notice", False)
    st.session_state.setdefault("voice_result", None)
    st.session_state.setdefault("toast_notice", None)


init_state()

if st.session_state.toast_notice:
    st.toast(st.session_state.toast_notice, icon=":material/check_circle:")
    st.session_state.toast_notice = None


def get_active_chat() -> Dict:
    return st.session_state.chats[st.session_state.active_chat_id]


def create_new_chat() -> None:
    new_id = f"chat-{uuid.uuid4().hex[:6]}"
    st.session_state.chats[new_id] = {
        "title": "Untitled Session",
        "created_at": datetime.now().strftime("%H:%M"),
        "messages": [],
    }
    st.session_state.active_chat_id = new_id
    st.session_state.active_page = "Conversation"
    st.session_state.draft_chat_prompt = None
    st.session_state.voice_draft_notice = False


def extract_uploaded_context(uploaded_files) -> str:
    if not uploaded_files:
        return ""
    blocks: List[str] = []
    for f in uploaded_files:
        name = f.name
        ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
        data = f.getvalue()
        try:
            if ext == "pdf":
                from pypdf import PdfReader

                reader = PdfReader(io.BytesIO(data))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
            elif ext == "pptx":
                from pptx import Presentation

                prs = Presentation(io.BytesIO(data))
                slides_text = []
                for idx, slide in enumerate(prs.slides, 1):
                    parts = [
                        shape.text
                        for shape in slide.shapes
                        if hasattr(shape, "text") and shape.text.strip()
                    ]
                    if parts:
                        slides_text.append(f"[Slide {idx}]\n" + "\n".join(parts))
                text = "\n\n".join(slides_text)
            elif ext == "docx":
                from docx import Document

                doc = Document(io.BytesIO(data))
                text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            else:
                text = data.decode("utf-8", errors="replace")
            blocks.append(f"--- ARTIFACT: {name} ---\n{text[:30000]}")
        except Exception as exc:
            blocks.append(f"--- ARTIFACT: {name} ---\n[Ingestion failed: {exc}]")
    return "\n\n".join(blocks)


def render_user_bubble(text: str) -> None:
    safe_text = html.escape(text).replace("\n", "<br>")
    st.markdown(
        f"<div class='user-bubble-wrap'><div class='user-bubble'>{safe_text}</div></div>",
        unsafe_allow_html=True,
    )


def render_processing_bar(label: str = "Synthesizing response...") -> str:
    return f"""
    <div class="processing-oval">
        <div class="processing-label">{html.escape(label)}</div>
        <div class="processing-track">
            <div class="processing-bar"></div>
        </div>
    </div>
    """


def log_usage(mode_label: str, model_name: str, latency_ms: int, in_tok: int, out_tok: int) -> None:
    st.session_state.usage_log.append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "mode": mode_label,
            "model": model_name,
            "latency_ms": latency_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        }
    )


api_key = get_api_key()
active_chat = get_active_chat()
session_total_tokens = sum(x["total_tokens"] for x in st.session_state.usage_log)
busy = st.session_state.is_processing
active_mode_display = MODE_LABELS.get(st.session_state.selected_mode, st.session_state.selected_mode)

# ==============================================================================
# SIDEBAR NAVIGATION & ORCHESTRATION CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">DINESH AI</div>
            <div class="sidebar-brand-sub">EXECUTIVE INTELLIGENCE CONSOLE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("+ New Session", width="stretch", disabled=busy, key="btn_new_session"):
        create_new_chat()
        st.rerun()

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section-label'>WORKSPACE MODULES</div>", unsafe_allow_html=True)
    chosen_page = st.radio(
        "Workspace Modules",
        options=PAGE_OPTIONS,
        index=PAGE_OPTIONS.index(st.session_state.active_page),
        label_visibility="collapsed",
        disabled=busy,
        key="nav_workspace_radio",
    )
    if chosen_page != st.session_state.active_page:
        st.session_state.active_page = chosen_page
        st.rerun()

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section-label'>INFERENCE POLICY</div>", unsafe_allow_html=True)
    chosen_mode = st.radio(
        "Inference Policy",
        options=MODE_KEYS,
        index=MODE_KEYS.index(st.session_state.selected_mode),
        format_func=lambda k: MODE_LABELS[k],
        label_visibility="collapsed",
        disabled=busy,
        key="nav_mode_radio",
    )
    if chosen_mode != st.session_state.selected_mode:
        st.session_state.selected_mode = chosen_mode
        st.rerun()

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-section-label'>SESSION ARCHIVE</div>", unsafe_allow_html=True)
    chat_ids = list(st.session_state.chats.keys())
    chat_titles = {cid: st.session_state.chats[cid]["title"] for cid in chat_ids}
    selected_cid = st.radio(
        "Session Archive",
        options=chat_ids,
        index=chat_ids.index(st.session_state.active_chat_id),
        format_func=lambda cid: chat_titles.get(cid, "Untitled Session"),
        label_visibility="collapsed",
        disabled=busy,
        key="nav_recent_chats_radio",
    )
    if selected_cid != st.session_state.active_chat_id and not busy:
        st.session_state.active_chat_id = selected_cid
        st.session_state.active_page = "Conversation"
        st.rerun()

    st.markdown("<div class='sidebar-divider'></div>", unsafe_allow_html=True)
    has_chat_content = bool(active_chat["messages"]) or bool(st.session_state.voice_draft_notice)
    if st.button(
        "Clear Chat",
        width="stretch",
        disabled=busy or not has_chat_content,
        key="btn_clear_chat",
    ):
        active_chat["messages"] = []
        active_chat["title"] = "Untitled Session"
        st.session_state.last_latency_ms = None
        st.session_state.last_route = "Standby"
        st.session_state.draft_chat_prompt = None
        st.session_state.voice_draft_notice = False
        st.session_state.toast_notice = "Chat cleared."
        st.rerun()


# ==============================================================================
# PAGE 1: CONVERSATION WORKSPACE
# ==============================================================================
if st.session_state.active_page == "Conversation":
    speed_label = (
        f"Latency: {st.session_state.last_latency_ms} ms"
        if st.session_state.last_latency_ms is not None
        else "Latency: Standby"
    )
    key_badge = "Gateway: Authenticated" if api_key else "Gateway: Key Missing"
    pill_class = "status-pill-green" if api_key else "status-pill-warn"

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-eyebrow">MULTIMODAL ORCHESTRATION SUITE</div>
            <div class="hero-title">Dinesh Executive AI Assistant</div>
            <div class="hero-sub">Adaptive synthesis, architectural analysis, artifact ingestion, and manual-dispatch voice dictation.</div>
            <div class="pill-row">
                <span class="status-pill-blue">Policy: {html.escape(active_mode_display)}</span>
                <span class="status-pill-blue">Orchestrator: {html.escape(st.session_state.last_route)}</span>
                <span class="status-pill-blue">{speed_label}</span>
                <span class="status-pill-blue">Context: {session_total_tokens:,} / {MODEL_TOKEN_LIMIT:,}</span>
                <span class="{pill_class}"><span class="live-dot"></span>{key_badge}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_key:
        st.error(
            "Add `GEMINI_API_KEY` inside `.streamlit/secrets.toml` or environment variables, then refresh the console.",
            title="Authentication credential missing",
        )

    col_attach, col_dictate, col_files = st.columns([1.45, 1.65, 4.4], vertical_alignment="center")
    with col_attach:
        with st.popover("+ Ingest Artifact", width="stretch", disabled=busy):
            uploaded_files = st.file_uploader(
                "Upload PDF, PPTX, DOCX, or source files",
                type=["pdf", "pptx", "docx", "txt", "md", "py", "csv", "json", "css", "html", "sql"],
                accept_multiple_files=True,
                key="chat_file_uploader",
            )
    file_context = extract_uploaded_context(uploaded_files)

    with col_dictate:
        with st.popover("Voice Dictation", width="stretch", disabled=busy, icon=":material/mic:"):
            st.caption("Stop recording manually when finished. Click **Stage into Composer** to review before sending.")
            if hasattr(st, "audio_input"):
                chat_voice = st.audio_input(
                    "Capture directive audio",
                    key="chat_manual_voice_input",
                    disabled=busy,
                )
                if chat_voice is not None and st.button(
                    "Stage into Composer",
                    width="stretch",
                    disabled=busy or not api_key,
                    key="btn_stage_chat_voice",
                ):
                    with st.spinner("Transcribing captured audio..."):
                        try:
                            transcript = transcribe_voice_for_chat(
                                api_key=api_key,
                                audio_bytes=chat_voice.getvalue(),
                                mime_type=getattr(chat_voice, "type", "audio/wav"),
                            )
                            if transcript:
                                st.session_state.draft_chat_prompt = transcript
                                st.session_state.voice_draft_notice = True
                                st.rerun()
                            else:
                                st.warning("No discernible speech detected. Please record again.")
                        except Exception as exc:
                            st.error(f"Transcription fault: {exc}")
            else:
                st.warning("Upgrade Streamlit to enable manual microphone capture.")

    with col_files:
        if uploaded_files:
            badges_html = "".join(
                f"<span class='file-badge'>{html.escape(f.name)}</span>" for f in uploaded_files
            )
            st.markdown(badges_html, unsafe_allow_html=True)

    # Quick-launch directives on empty thread
    if not active_chat["messages"] and not busy:
        st.markdown(
            "<div class='section-kicker'>EXECUTIVE DIRECTIVE TEMPLATES</div>",
            unsafe_allow_html=True,
        )
        q1, q2, q3 = st.columns(3)
        with q1:
            if st.button("Distill attached artifact", width="stretch", key="ql_artifact"):
                st.session_state.pending_prompt = "Distill the attached artifact into executive takeaways, risks, and action items."
                st.session_state.is_processing = True
                st.rerun()
        with q2:
            if st.button("Architect Python subsystem", width="stretch", key="ql_arch"):
                st.session_state.pending_prompt = "Design a modular, production-grade Python architecture with clean separation of concerns."
                st.session_state.is_processing = True
                st.rerun()
        with q3:
            if st.button("Benchmark algorithmic complexity", width="stretch", key="ql_algo"):
                st.session_state.pending_prompt = "Compare sliding window vs two-pointer paradigms in Python with complexity bounds and annotated examples."
                st.session_state.is_processing = True
                st.rerun()

    # Render conversation history
    for msg in active_chat["messages"]:
        if msg["role"] == "user":
            render_user_bubble(msg["content"])
        else:
            with st.chat_message("assistant"):
                st.markdown(msg["content"])

    # Stage transcribed dictation directly inside the composer BEFORE widget instantiation
    if st.session_state.draft_chat_prompt:
        st.session_state.main_chat_input = st.session_state.draft_chat_prompt
        st.session_state.draft_chat_prompt = None

    if st.session_state.voice_draft_notice and not busy:
        st.markdown(
            """
            <div class="staged-banner">
                <span class="staged-dot"></span>
                Transcript staged inside the composer — inspect or refine, then click the <b>Send</b> button to dispatch.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Chat input: manual audio cutoff transcribes into draft instead of auto-sending
    chat_input_params = inspect.signature(st.chat_input).parameters
    supports_inline_audio = "accept_audio" in chat_input_params

    new_prompt = None
    if supports_inline_audio:
        submission = st.chat_input(
            "Awaiting synthesis..." if busy else "Enter a directive or dictate via microphone (manual send)...",
            key="main_chat_input",
            accept_audio=True,
            disabled=busy,
        )
        if submission and not busy:
            audio_obj = getattr(submission, "audio", None)
            typed_text = (getattr(submission, "text", None) or "").strip()
            if isinstance(submission, str):
                typed_text = submission.strip()

            if audio_obj is not None:
                if not api_key:
                    st.stop()
                with st.spinner("Transcribing voice to composer draft (not sent yet)..."):
                    try:
                        transcript = transcribe_voice_for_chat(
                            api_key=api_key,
                            audio_bytes=audio_obj.getvalue(),
                            mime_type=getattr(audio_obj, "type", "audio/wav"),
                        )
                    except Exception as exc:
                        st.error(f"Audio transcription fault: {exc}")
                        transcript = ""
                if transcript:
                    combined = f"{typed_text} {transcript}".strip() if typed_text else transcript
                    st.session_state.draft_chat_prompt = combined
                    st.session_state.voice_draft_notice = True
                    st.rerun()
                else:
                    st.toast("No discernible speech detected. Please record again.", icon=":material/mic_off:")
            elif typed_text:
                new_prompt = typed_text
    else:
        typed = st.chat_input(
            "Awaiting synthesis..." if busy else "Enter a directive...",
            key="main_chat_input",
            disabled=busy,
        )
        if typed and not busy:
            new_prompt = typed.strip()

    # Dispatch only when the user explicitly submits via the Send button / Enter
    if new_prompt:
        if not api_key:
            st.stop()
        st.session_state.voice_draft_notice = False
        st.session_state.pending_prompt = new_prompt
        st.session_state.is_processing = True
        st.rerun()

    # Execute queued prompt with incremental token streaming
    if st.session_state.is_processing and st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        if not active_chat["messages"]:
            title_src = prompt.strip()
            active_chat["title"] = title_src[:28] + ("..." if len(title_src) > 28 else "")

        history_before = list(active_chat["messages"])
        active_chat["messages"].append({"role": "user", "content": prompt})
        render_user_bubble(prompt)

        with st.chat_message("assistant"):
            status_slot = st.empty()
            status_slot.markdown(
                render_processing_bar(f"Synthesizing under {active_mode_display}..."),
                unsafe_allow_html=True,
            )
            try:
                chunk_gen, meta = stream_reply_fast(
                    api_key=api_key,
                    selected_mode=st.session_state.selected_mode,
                    history=history_before,
                    prompt=prompt,
                    file_context=file_context,
                )
                status_slot.empty()
                full_response = st.write_stream(chunk_gen)

                elapsed_ms = int((time.perf_counter() - meta["start_ts"]) * 1000)
                st.session_state.last_latency_ms = elapsed_ms
                st.session_state.last_route = meta.get("route_label", meta["route"])

                log_usage(
                    mode_label=meta.get("route_label", meta["route"]),
                    model_name=meta["model"],
                    latency_ms=elapsed_ms,
                    in_tok=meta["input_tokens"],
                    out_tok=meta["output_tokens"],
                )

                active_chat["messages"].append(
                    {"role": "assistant", "content": full_response}
                )
            except Exception as exc:
                status_slot.empty()
                active_chat["messages"].append(
                    {"role": "assistant", "content": f"Execution fault: {exc}"}
                )
            finally:
                st.session_state.is_processing = False
                st.session_state.pending_prompt = None
                st.rerun()


# ==============================================================================
# PAGE 2: SPEECH INTELLIGENCE STUDIO
# ==============================================================================
elif st.session_state.active_page == "Speech Intelligence":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">MULTIMODAL ACOUSTIC PIPELINE</div>
            <div class="hero-title">Speech Intelligence Studio</div>
            <div class="hero-sub">Manual-cutoff voice capture with deterministic cross-lingual translation or direct spoken-inquiry synthesis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_key:
        st.error(
            "Add `GEMINI_API_KEY` inside `.streamlit/secrets.toml` to enable acoustic processing.",
            title="Authentication credential missing",
        )
    elif not hasattr(st, "audio_input"):
        st.warning("Upgrade Streamlit to enable microphone capture: `pip install --upgrade streamlit`.")
    else:
        st.markdown(
            """
            <div class="voice-wave-box">
                <div class="voice-badge-label">ACOUSTIC CAPTURE READY — MANUAL TERMINATION &amp; DISPATCH</div>
                <div class="wave-bars">
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                    <div class="wave-bar"></div>
                </div>
                <div class="voice-caption">Press the microphone to capture, stop manually when finished, verify playback, then click <b>Send &amp; Execute</b>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_lang, c_task = st.columns(2)
        with c_lang:
            target_lang = st.selectbox(
                "Target Output Language",
                ["English", "Tamil", "Hindi", "Spanish", "French", "German", "Japanese"],
                key="voice_target_lang",
            )
        with c_task:
            voice_task_label = st.selectbox(
                "Processing Directive",
                list(VOICE_TASKS.keys()),
                key="voice_task_action",
            )

        selected_task_key = VOICE_TASKS[voice_task_label]
        if selected_task_key == "translate":
            st.caption(":blue-badge[Lexical Transfer] Transcribes the source utterance verbatim and renders an idiomatic translation.")
        else:
            st.caption(":blue-badge[Direct Query Synthesis] Comprehends your spoken question in any language and returns an authoritative answer in the target language.")

        audio_clip = st.audio_input(
            "Capture voice payload (stop manually when complete)",
            key="voice_studio_recorder",
        )

        b_send, b_clear = st.columns([3, 1], vertical_alignment="center")
        with b_send:
            send_clicked = st.button(
                "Send & Execute",
                icon=":material/send:",
                width="stretch",
                disabled=audio_clip is None,
                key="btn_voice_send_execute",
            )
        with b_clear:
            clear_clicked = st.button(
                "Clear Result",
                width="stretch",
                disabled=st.session_state.voice_result is None,
                key="btn_voice_clear_result",
            )

        if clear_clicked:
            st.session_state.voice_result = None
            st.rerun()

        if send_clicked and audio_clip is not None:
            proc_slot = st.empty()
            stage_label = (
                f"Executing cross-lingual translation to {target_lang}..."
                if selected_task_key == "translate"
                else f"Synthesizing direct response in {target_lang}..."
            )
            proc_slot.markdown(render_processing_bar(stage_label), unsafe_allow_html=True)
            try:
                t0 = time.perf_counter()
                result_text, in_tok, out_tok = translate_or_transcribe_voice(
                    api_key=api_key,
                    audio_bytes=audio_clip.getvalue(),
                    target_language=target_lang,
                    task_type=voice_task_label,
                    mime_type=getattr(audio_clip, "type", "audio/wav"),
                )
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                proc_slot.empty()

                log_usage(
                    mode_label="Speech Intelligence",
                    model_name="gemini-3.5-flash-lite",
                    latency_ms=elapsed_ms,
                    in_tok=in_tok,
                    out_tok=out_tok,
                )
                st.session_state.voice_result = {
                    "task_label": voice_task_label,
                    "task_key": selected_task_key,
                    "target_lang": target_lang,
                    "latency_ms": elapsed_ms,
                    "tokens": in_tok + out_tok,
                    "text": result_text,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }
            except Exception as exc:
                proc_slot.empty()
                st.error(f"Acoustic processing fault: {exc}", title="Execution failed")

        # Persist rendered result across dropdown interactions
        if st.session_state.voice_result:
            vr = st.session_state.voice_result
            badge_title = (
                f"Lexical Transfer ({vr['target_lang']})"
                if vr["task_key"] == "translate"
                else f"Direct Query Synthesis ({vr['target_lang']})"
            )
            st.markdown(
                f"""
                <div class="kpi-card voice-result-card">
                    <div class="kpi-label">{html.escape(badge_title)} &nbsp;|&nbsp; {vr['latency_ms']} ms &nbsp;|&nbsp; {vr['tokens']:,} tokens &nbsp;|&nbsp; {vr['timestamp']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.container(border=True, key="voice_result_body"):
                st.markdown(vr["text"])


# ==============================================================================
# PAGE 3: TELEMETRY & QUOTAS
# ==============================================================================
elif st.session_state.active_page == "Telemetry & Quotas":
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-eyebrow">OBSERVABILITY &amp; GOVERNANCE</div>
            <div class="hero-title">Telemetry &amp; Quota Analytics</div>
            <div class="hero-sub">Real-time instrumentation for inference latency, context utilization, and rate-envelope compliance.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    logs = st.session_state.usage_log
    total_reqs = len(logs)
    total_tokens = sum(x["total_tokens"] for x in logs)
    avg_latency = int(sum(x["latency_ms"] for x in logs) / total_reqs) if total_reqs else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Session Invocations</div><div class='kpi-value'>{total_reqs}</div><div class='kpi-note'>Dispatched API Calls</div></div>",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Cumulative Tokens</div><div class='kpi-value'>{total_tokens:,}</div><div class='kpi-note'>Envelope: {MODEL_TOKEN_LIMIT:,}</div></div>",
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Mean Latency</div><div class='kpi-value'>{avg_latency} ms</div><div class='kpi-note'>End-to-End Turnaround</div></div>",
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            "<div class='kpi-card'><div class='kpi-label'>Quota Governance</div><div class='kpi-value'>Throttled Tier</div><div class='kpi-note'>Rolling RPM / RPD Window</div></div>",
            unsafe_allow_html=True,
        )

    if logs:
        g1, g2 = st.columns(2)
        times = [x["time"] for x in logs]
        tokens = [x["total_tokens"] for x in logs]
        latencies = [x["latency_ms"] for x in logs]

        with g1:
            fig_tok = go.Figure(
                go.Bar(
                    x=times,
                    y=tokens,
                    marker=dict(color="#2563EB", cornerradius=10),
                    name="Tokens",
                )
            )
            fig_tok.update_layout(
                title="Token Consumption per Invocation",
                xaxis_title="Timestamp",
                yaxis_title="Tokens",
                template="plotly_white",
                height=320,
                margin=dict(l=20, r=20, t=48, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(
                fig_tok,
                width="stretch",
                alt="Bar chart showing token consumption for each session invocation over time",
            )

        with g2:
            fig_lat = go.Figure(
                go.Scatter(
                    x=times,
                    y=latencies,
                    mode="lines+markers",
                    line=dict(color="#1D4ED8", width=3),
                    marker=dict(size=9, color="#1E40AF", line=dict(width=2, color="#FFFFFF")),
                    fill="tozeroy",
                    fillcolor="rgba(37, 99, 235, 0.08)",
                    name="Latency (ms)",
                )
            )
            fig_lat.update_layout(
                title="Inference Latency Profile (ms)",
                xaxis_title="Timestamp",
                yaxis_title="Milliseconds",
                template="plotly_white",
                height=320,
                margin=dict(l=20, r=20, t=48, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(248,250,252,0.7)",
            )
            st.plotly_chart(
                fig_lat,
                width="stretch",
                alt="Area line chart tracking inference latency in milliseconds across session requests",
            )
    else:
        st.info("Dispatch at least one directive in Conversation or Speech Intelligence to hydrate live telemetry graphs.")

    st.markdown(
        """
        <div class="kpi-card" style="margin-top:14px;">
            <div class="kpi-label">Operational Parameters &amp; Envelope</div>
            <ul style="margin-top:10px; font-size:13px; color:#334155; line-height:1.75;">
                <li><b>Context Horizon (1,000,000 tokens):</b> Accommodates expansive codebases, multi-chapter documentation, and high-density technical artifacts within a single orchestration window.</li>
                <li><b>Incremental Token Streaming:</b> Real-time server-sent chunking minimizes perceived latency across Adaptive Routing, Concise Briefing, and Deep Analytical Synthesis.</li>
                <li><b>Multimodal Ingestion Pipeline:</b> Supports PDF, PPTX, DOCX, structured CSV/JSON payloads, source code, and raw PCM WAV audio streams.</li>
                <li><b>Manual Dispatch Protocol:</b> Acoustic recordings terminate strictly on operator command and remain staged until explicit Send confirmation.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
