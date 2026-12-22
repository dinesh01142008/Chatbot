import os
import time
from typing import Dict, Generator, List, Tuple
import streamlit as st
from google import genai
from google.genai import types

# Stable, low-latency multimodal model supporting text, documents, and audio inputs
PRIMARY_MODEL = "gemini-3.5-flash-lite"

MODE_INSTRUCTIONS = {
    "Everyday Help": (
        "You are Dinesh Personal AI Assistant, an articulate executive collaborator. "
        "Respond with clarity, precision, and composed conciseness. Use crisp bullet points "
        "and well-structured prose. Never use emojis."
    ),
    "Deeper Analysis": (
        "You are Dinesh Personal AI Assistant operating in Deeper Analysis mode — a principal "
        "systems architect and analytical strategist. Deliver a rigorous, comprehensive breakdown "
        "featuring structured headings, first-principles reasoning, trade-off matrices, edge cases, "
        "and concrete implementation examples. Never use emojis."
    ),
    "Auto": (
        "You are Dinesh Personal AI Assistant, an adaptive intelligence collaborator. "
        "Calibrate response depth dynamically: keep straightforward inquiries concise and direct, "
        "while providing rigorous, structured synthesis for complex technical queries or attached artifacts. "
        "Never use emojis."
    ),
}

# Canonical key -> display label mapping so UI wording never breaks routing
MODE_LABELS = {
    "Auto": "Adaptive Routing",
    "Everyday Help": "Concise Briefing",
    "Deeper Analysis": "Deep Analytical Synthesis",
}


def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                return val
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "").strip()


@st.cache_resource(show_spinner=False)
def get_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def _extract_response_text(response) -> str:
    """Safely extract non-thought text from a GenerateContentResponse."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    candidates = getattr(response, "candidates", None) or []
    parts_out: List[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            if getattr(part, "thought", False):
                continue
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text.strip():
                parts_out.append(part_text.strip())
    if parts_out:
        return "\n\n".join(parts_out)

    # Surface finish reason if output was unexpectedly empty
    if candidates:
        reason = getattr(candidates[0], "finish_reason", None)
        if reason:
            return f"No textual output generated (finish reason: {reason}). Please re-record clearly and retry."
    return "No discernible speech detected. Please verify microphone input and try again."


def _extract_usage_tokens(response) -> Tuple[int, int]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0, 0
    in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    return in_tok, out_tok


def _normalize_audio_mime(mime_type: str | None) -> str:
    cleaned = (mime_type or "").split(";")[0].strip().lower()
    if cleaned in {"audio/wav", "audio/x-wav", "audio/wave"}:
        return "audio/wav"
    if cleaned.startswith("audio/"):
        return cleaned
    return "audio/wav"


def build_contents(
    history: List[Dict[str, str]],
    prompt: str,
    file_context: str,
    max_turns: int = 8,
) -> List[types.Content]:
    contents: List[types.Content] = []
    for msg in history[-max_turns:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part.from_text(text=msg["content"])],
            )
        )

    final_prompt = prompt
    if file_context:
        clipped_context = file_context[:14000]
        final_prompt = (
            "Attached artifact context:\n\n"
            f"{clipped_context}\n\n"
            f"User directive:\n{prompt}"
        )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=final_prompt)],
        )
    )
    return contents


def stream_reply_fast(
    api_key: str,
    selected_mode: str,
    history: List[Dict[str, str]],
    prompt: str,
    file_context: str = "",
) -> Tuple[Generator[str, None, None], Dict]:
    """Stream replies incrementally for minimal time-to-first-token."""
    mode_key = selected_mode if selected_mode in MODE_INSTRUCTIONS else "Auto"
    client = get_genai_client(api_key)
    contents = build_contents(history=history, prompt=prompt, file_context=file_context)

    config = types.GenerateContentConfig(
        system_instruction=MODE_INSTRUCTIONS[mode_key],
        temperature=0.35 if mode_key == "Deeper Analysis" else 0.6,
        max_output_tokens=2048 if mode_key == "Deeper Analysis" else 1024,
    )

    meta: Dict = {
        "model": PRIMARY_MODEL,
        "route": mode_key,
        "route_label": MODE_LABELS.get(mode_key, mode_key),
        "start_ts": time.perf_counter(),
        "input_tokens": 0,
        "output_tokens": 0,
    }

    def _generator() -> Generator[str, None, None]:
        response_stream = client.models.generate_content_stream(
            model=PRIMARY_MODEL,
            contents=contents,
            config=config,
        )
        for chunk in response_stream:
            usage = getattr(chunk, "usage_metadata", None)
            if usage:
                meta["input_tokens"] = getattr(usage, "prompt_token_count", 0) or 0
                meta["output_tokens"] = getattr(usage, "candidates_token_count", 0) or 0
            text = getattr(chunk, "text", None)
            if text:
                yield text

    return _generator(), meta


def transcribe_voice_for_chat(
    api_key: str,
    audio_bytes: bytes,
    mime_type: str | None = "audio/wav",
) -> str:
    if not audio_bytes:
        return ""
    client = get_genai_client(api_key)
    audio_part = types.Part.from_bytes(
        data=audio_bytes,
        mime_type=_normalize_audio_mime(mime_type),
    )
    config = types.GenerateContentConfig(
        system_instruction=(
            "You are a precision speech-to-text transcription engine. "
            "Output exclusively the verbatim spoken words in the speaker's language, "
            "with accurate punctuation and zero commentary."
        ),
        temperature=0.0,
        max_output_tokens=1024,
    )
    response = client.models.generate_content(
        model=PRIMARY_MODEL,
        contents=[
            audio_part,
            "Transcribe this audio recording verbatim. Return only the spoken text.",
        ],
        config=config,
    )
    text = _extract_response_text(response)
    if text.startswith("No discernible speech") or text.startswith("No textual output"):
        return ""
    return text


def translate_or_transcribe_voice(
    api_key: str,
    audio_bytes: bytes,
    target_language: str,
    task_type: str,
    mime_type: str | None = "audio/wav",
) -> Tuple[str, int, int]:
    """Process spoken audio either for cross-lingual translation or direct spoken-query answering."""
    if not audio_bytes:
        raise ValueError("No audio payload captured. Record a voice clip before dispatching.")

    client = get_genai_client(api_key)
    audio_part = types.Part.from_bytes(
        data=audio_bytes,
        mime_type=_normalize_audio_mime(mime_type),
    )

    normalized_task = (task_type or "").strip().lower()
    is_translate = "translate" in normalized_task

    if is_translate:
        system_instruction = (
            "You are an executive multilingual translation engine. "
            "Never answer questions in the audio — strictly transcribe and translate. "
            "Never use emojis."
        )
        prompt_text = (
            f"Carefully listen to the attached audio recording (any spoken language).\n"
            f"Respond strictly using this two-part format:\n\n"
            f"Source Transcript:\n<verbatim transcription in the original spoken language>\n\n"
            f"{target_language} Translation:\n<natural, idiomatic translation into {target_language}>"
        )
        temperature = 0.25
        max_tokens = 1400
    else:
        system_instruction = (
            "You are a senior multilingual intelligence analyst processing a spoken inquiry. "
            "Do NOT merely translate the speaker's words. You MUST understand what the speaker "
            "asked or stated in ANY language (English, Tamil, Hindi, Spanish, French, German, Japanese, etc.) "
            "and deliver a substantive, accurate, direct answer strictly in the requested target language. "
            "If the audio contains a statement or directive rather than a question, address it thoughtfully "
            "and directly. Never use emojis."
        )
        prompt_text = (
            f"Listen carefully to the attached audio recording and fulfill the spoken query.\n"
            f"Respond strictly using this two-part format:\n\n"
            f"Captured Inquiry:\n<exact transcription of what the speaker said in its original language>\n\n"
            f"Synthesized Response ({target_language}):\n<complete, direct, authoritative answer to the inquiry written strictly in {target_language}>"
        )
        temperature = 0.45
        max_tokens = 1800

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    response = client.models.generate_content(
        model=PRIMARY_MODEL,
        contents=[audio_part, prompt_text],
        config=config,
    )
    in_tok, out_tok = _extract_usage_tokens(response)
    result_text = _extract_response_text(response)
    return result_text, in_tok, out_tok
