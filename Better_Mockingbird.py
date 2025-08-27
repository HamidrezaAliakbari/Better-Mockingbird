
# Better Mockingbird — v2
# Streamlit app for recording/uploading audio → Whisper transcription → optional LLM cleanup
# Author: ChatGPT (rebuild)
# --------------------------------------------------------------
# Features
# - Upload or record audio (WAV/MP3/M4A/WEBM/OGG).
# - Choose local Whisper (open-source) or OpenAI Whisper API.
# - Optional "Error Correction Agent" (GPT-4o-mini / GPT-4o) to fix common ASR errors without hallucinating.
# - Side-by-side: raw vs corrected transcript, plus a word-level-ish diff (token diff).
# - Download buttons: .txt for both versions; .srt when segments are available (local Whisper or API verbose JSON).
# - Lightweight dependencies; works offline with local Whisper (requires ffmpeg).
#
# Notes
# - Local Whisper needs ffmpeg installed on your machine.
# - OpenAI features require an API key in the sidebar.
# - SRT export uses segment timestamps if provided by the engine (local Whisper).

import os
import io
import difflib
import tempfile
from datetime import timedelta

import streamlit as st

# Optional component for browser recording (kept minimal)
try:
    from audio_recorder_streamlit import audio_recorder
    HAS_RECORDER = True
except Exception:
    HAS_RECORDER = False

# Lazy imports to speed up app boot
def _lazy_import_openai():
    from openai import OpenAI
    return OpenAI

def _lazy_import_whisper():
    import whisper
    return whisper

# ---------------------------
# Helpers
# ---------------------------

def seconds_to_timestamp(s: float) -> str:
    # Convert seconds to SRT timestamp: HH:MM:SS,ms
    if s is None:
        s = 0.0
    td = timedelta(seconds=max(0.0, float(s)))
    # SRT expects comma for milliseconds
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    millis = int(td.microseconds / 1000)
    # Add days from td (in case very long audio)
    hours += td.days * 24
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"

def segments_to_srt(segments):
    # segments: list of dicts with 'start', 'end', 'text'
    out_lines = []
    for i, seg in enumerate(segments, start=1):
        start_ts = seconds_to_timestamp(seg.get("start"))
        end_ts = seconds_to_timestamp(seg.get("end"))
        text = (seg.get("text") or "").strip()
        out_lines.append(str(i))
        out_lines.append(f"{start_ts} --> {end_ts}")
        out_lines.append(text)
        out_lines.append("")
    return "\n".join(out_lines).strip() + "\n"

def diff_html(a: str, b: str) -> str:
    # Word-level diff, returns HTML with insertions/deletions highlighted
    a_tokens = a.split()
    b_tokens = b.split()
    sm = difflib.SequenceMatcher(a=a_tokens, b=b_tokens)
    html = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            html.append(" ".join(a_tokens[i1:i2]))
        elif op == "insert":
            html.append(f"<ins>{' '.join(b_tokens[j1:j2])}</ins>")
        elif op == "delete":
            html.append(f"<del>{' '.join(a_tokens[i1:i2])}</del>")
        elif op == "replace":
            html.append(f"<del>{' '.join(a_tokens[i1:i2])}</del>")
            html.append(f"<ins>{' '.join(b_tokens[j1:j2])}</ins>")
    return "<p style='line-height:1.9'>" + " ".join(html) + "</p>"

def save_download_button(label, data_bytes, file_name, mime="text/plain"):
    st.download_button(label, data=data_bytes, file_name=file_name, mime=mime, use_container_width=True)

def run_local_whisper(audio_path, model_size="base", language=None, task="transcribe"):
    whisper = _lazy_import_whisper()
    model = whisper.load_model(model_size)
    result = model.transcribe(audio_path, task=task, language=language)  # returns dict with 'text', 'segments'
    text = (result.get("text") or "").strip()
    segments = result.get("segments") or []
    # Normalize for SRT writer
    norm_segments = []
    for s in segments:
        norm_segments.append({
            "start": s.get("start"),
            "end": s.get("end"),
            "text": s.get("text", "").strip()
        })
    return text, norm_segments

def run_openai_whisper(audio_path, api_key):
    OpenAI = _lazy_import_openai()
    client = OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        # Keeping it simple & robust; we focus on text (segments may not be available on all accounts/endpoints)
        resp = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )
    text = (resp.text or "").strip()
    # API may not return segments → no SRT in that case
    return text, []

def run_error_correction_llm(text, api_key, model="gpt-4o-mini"):
    OpenAI = _lazy_import_openai()
    client = OpenAI(api_key=api_key)
    sys_prompt = (
        "You are a careful transcription editor. "
        "Fix casing, punctuation, and obvious ASR mistakes. "
        "Do NOT add content that wasn't spoken. "
        "If a word/name is unclear, keep it and append '[?]'. "
        "Preserve paragraph breaks if present."
    )
    user_prompt = f"Clean up this transcript without changing meaning:\n\n{text}"
    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt}
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"LLM correction failed: {e}")

def bytes_to_temp_audio(data: bytes, suffix=".wav") -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.flush()
    tmp.close()
    return tmp.name

def file_uploader_or_recorder():
    st.markdown("### Step 1: Upload or Record Audio")
    input_mode = st.radio(
        "Choose input method:",
        ["Upload Audio"] + (["Record Audio"] if HAS_RECORDER else []),
        horizontal=True
    )

    audio_bytes = None
    uploaded_name = None

    if input_mode == "Upload Audio":
        f = st.file_uploader(
            "Upload an audio file",
            type=["wav", "mp3", "m4a", "aac", "ogg", "flac", "webm"],
            accept_multiple_files=False
        )
        if f is not None:
            audio_bytes = f.read()
            uploaded_name = f.name
            st.audio(audio_bytes, format="audio/wav")
    else:
        st.caption("Click to start/stop recording (WAV).")
        audio_bytes = audio_recorder(pause_threshold=3.0)  # returns WAV bytes
        if audio_bytes:
            uploaded_name = "recording.wav"
            st.audio(audio_bytes, format="audio/wav")

    return audio_bytes, uploaded_name

def main():
    st.set_page_config(page_title="Better Mockingbird", page_icon="🗒️", layout="wide")
    st.title("🕊️ Better Mockingbird")
    st.write("Upload or record audio → Transcribe with Whisper → (optional) Fix errors with an LLM.")

    with st.sidebar:
        st.header("API Key Settings")
        use_env = st.checkbox("Use OPENAI_API_KEY from environment", value=True)
        api_key = None if use_env else st.text_input("Paste your OpenAI API key", type="password")

        if use_env and os.getenv("OPENAI_API_KEY"):
            api_key = os.getenv("OPENAI_API_KEY")
            st.success("Using environment key.")
        elif not use_env:
            st.caption("Your key is used only for this session.")
        else:
            st.info("No API key found. Local Whisper still works; LLM features will be disabled.")

        st.header("Transcription Engine")
        engine = st.radio(
            "Choose engine:",
            ["Local Whisper (open-source)", "OpenAI Whisper API"],
            help="Local works offline (needs ffmpeg). API requires an OpenAI key."
        )
        if engine == "Local Whisper (open-source)":
            model_size = st.selectbox("Whisper model size", ["tiny", "base", "small", "medium", "large"], index=1)
            language = st.text_input("Language (optional, e.g., 'en')", value="")
        else:
            model_size = None
            language = ""

        st.header("Error Correction Agent")
        enable_ec = st.checkbox("Enable LLM correction", value=True)
        ec_model = st.selectbox("LLM model", ["gpt-4o-mini", "gpt-4o"], index=0, help="Used only if correction is enabled.")

    audio_bytes, uploaded_name = file_uploader_or_recorder()

    has_audio = audio_bytes is not None
    can_use_api = api_key is not None and len(api_key.strip()) > 0

    if st.button("🚀 Transcribe Audio", type="primary", use_container_width=True, disabled=not has_audio):
        if not has_audio:
            st.warning("Please upload or record audio first.")
            st.stop()

        # Save audio to a temp file with a reasonable suffix
        suffix = ".wav"
        if uploaded_name and "." in uploaded_name:
            suffix = "." + uploaded_name.rsplit(".", 1)[-1].lower()
        audio_path = bytes_to_temp_audio(audio_bytes, suffix=suffix)

        with st.status("Transcribing...", expanded=True) as status:
            try:
                if engine == "Local Whisper (open-source)":
                    st.write(f"Running local Whisper ({model_size})…")
                    text, segments = run_local_whisper(audio_path, model_size=model_size, language=(language or None))
                else:
                    if not can_use_api:
                        st.error("OpenAI API key required for API transcription. Set it in the sidebar.")
                        st.stop()
                    st.write("Calling OpenAI Whisper API…")
                    text, segments = run_openai_whisper(audio_path, api_key)
                status.update(label="Transcription complete ✅", state="complete")
            except Exception as e:
                st.error(f"Transcription failed: {e}")
                st.stop()

        corrected = None
        if enable_ec:
            if not can_use_api:
                st.info("No API key → skipping error correction.")
            else:
                with st.status("Running Error Correction Agent…", expanded=True) as status:
                    try:
                        corrected = run_error_correction_llm(text, api_key, model=ec_model)
                        status.update(label="Correction complete ✅", state="complete")
                    except Exception as e:
                        st.warning(f"Correction failed (showing raw transcript instead): {e}")
                        corrected = None

        # Results
        st.subheader("Step 2: Results")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Raw transcript**")
            st.text_area("raw", value=text, height=300, label_visibility="collapsed")
            save_download_button("Download raw .txt", text.encode("utf-8"), (uploaded_name or "audio").rsplit(".",1)[0] + "_raw.txt")

        with col2:
            st.markdown("**Corrected transcript**" + (" (LLM)" if corrected else " (same as raw)"))
            show_text = corrected or text
            st.text_area("corrected", value=show_text, height=300, label_visibility="collapsed")
            save_download_button("Download corrected .txt", show_text.encode("utf-8"), (uploaded_name or "audio").rsplit(".",1)[0] + "_corrected.txt")

        # Diff viewer
        try:
            if corrected and corrected.strip() != text.strip():
                st.markdown("#### Changes (diff)")
                st.caption("Green = insertions, Red = deletions")
                st.markdown(
                    """
                    <style>
                    ins { background: #e6ffed; text-decoration: none; }
                    del { background: #ffeef0; text-decoration: line-through; }
                    </style>
                    """,
                    unsafe_allow_html=True
                )
                st.markdown(diff_html(text, corrected), unsafe_allow_html=True)
        except Exception:
            pass

        # SRT export if we have segments
        if segments:
            try:
                srt_text = segments_to_srt(segments)
                save_download_button("Download subtitles (.srt)", srt_text.encode("utf-8"), (uploaded_name or "audio").rsplit(".",1)[0] + ".srt", mime="text/plain")
            except Exception as e:
                st.warning(f"Couldn't build SRT: {e}")

        # Optional quick summary (if API available)
        if can_use_api and st.toggle("Generate quick summary (optional)"):
            try:
                OpenAI = _lazy_import_openai()
                client = OpenAI(api_key=api_key)
                prompt = f"Summarize this transcript in 5 bullets, faithful and concise:\n\n{(corrected or text)[:12000]}"
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    temperature=0.2,
                    messages=[
                        {"role": "system", "content": "You are a precise summarizer."},
                        {"role": "user", "content": prompt},
                    ],
                )
                summary = resp.choices[0].message.content.strip()
                st.markdown("### Summary")
                st.write(summary)
            except Exception as e:
                st.warning(f"Summary failed: {e}")

        # Cleanup temp file
        try:
            os.remove(audio_path)
        except Exception:
            pass


if __name__ == "__main__":
    main()
