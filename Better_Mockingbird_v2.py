
# Better Mockingbird — v2.1 (with Demo Mode)
import os
import io
import difflib
import tempfile
from datetime import timedelta

import streamlit as st

try:
    from audio_recorder_streamlit import audio_recorder
    HAS_RECORDER = True
except Exception:
    HAS_RECORDER = False

def _lazy_import_openai():
    from openai import OpenAI
    return OpenAI

def _lazy_import_whisper():
    import whisper
    return whisper

def seconds_to_timestamp(s: float) -> str:
    from datetime import timedelta
    td = timedelta(seconds=max(0.0, float(s or 0.0)))
    h = td.days * 24 + td.seconds // 3600
    m = (td.seconds % 3600) // 60
    sec = td.seconds % 60
    ms = int(td.microseconds / 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

def segments_to_srt(segments):
    out = []
    for i, seg in enumerate(segments, 1):
        out.append(str(i))
        out.append(f"{seconds_to_timestamp(seg.get('start'))} --> {seconds_to_timestamp(seg.get('end'))}")
        out.append(seg.get("text","").strip())
        out.append("")
    return "\n".join(out).strip() + "\n"

def diff_html(a: str, b: str) -> str:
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
    result = model.transcribe(audio_path, task=task, language=language)
    text = (result.get("text") or "").strip()
    segments = result.get("segments") or []
    norm_segments = [{"start": s.get("start"), "end": s.get("end"), "text": (s.get("text") or "").strip()} for s in segments]
    return text, norm_segments

def run_openai_whisper(audio_path, api_key):
    OpenAI = _lazy_import_openai()
    client = OpenAI(api_key=api_key)
    with open(audio_path, "rb") as f:
        resp = client.audio.transcriptions.create(model="whisper-1", file=f)
    return (resp.text or "").strip(), []

def run_error_correction_llm(text, api_key, model="gpt-4o-mini"):
    OpenAI = _lazy_import_openai()
    client = OpenAI(api_key=api_key)
    sys_prompt = (
        "You are a careful transcription editor. "
        "Fix casing, punctuation, and obvious ASR mistakes without adding new content. "
        "If a word is unclear, keep it and append '[?]'. "
    )
    user_prompt = f"Clean up this transcript without changing meaning:\n\n{text}"
    resp = client.chat.completions.create(
        model=model, temperature=0.2,
        messages=[{"role":"system","content":sys_prompt},{"role":"user","content":user_prompt}],
    )
    return resp.choices[0].message.content.strip()

def bytes_to_temp_audio(data: bytes, suffix=".wav") -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(data)
    tmp.flush()
    tmp.close()
    return tmp.name

def load_demo_payload():
    demo_text = (
        "Hello, this is Better Mockingbird. I'm recording a short demo to test transcription. "
        "The quick brown fox jumps over the lazy dog. Thank you!"
    )
    corrected = (
        "Hello, this is Better Mockingbird. I'm recording a short demo to test transcription. "
        "The quick brown fox jumps over the lazy dog. Thank you."
    )
    segments = [
        {"start": 0.0, "end": 3.8, "text": "Hello, this is Better Mockingbird."},
        {"start": 3.8, "end": 7.6, "text": "I'm recording a short demo to test transcription."},
        {"start": 7.6, "end": 11.2, "text": "The quick brown fox jumps over the lazy dog."},
        {"start": 11.2, "end": 13.0, "text": "Thank you!"},
    ]
    return demo_text, corrected, segments

def file_uploader_or_recorder(has_demo=False):
    st.markdown("### Step 1: Upload or Record Audio")
    opts = ["Upload Audio"]
    if HAS_RECORDER: opts.append("Record Audio")
    if has_demo: opts.append("Use Demo Sample")
    input_mode = st.radio("Choose input method:", opts, horizontal=True)

    if input_mode == "Upload Audio":
        f = st.file_uploader(
            "Upload an audio file",
            type=["wav","mp3","m4a","aac","ogg","flac","webm"],
            accept_multiple_files=False,
        )
        if f is not None:
            data = f.read()
            st.audio(data, format="audio/wav")
            return data, f.name, "upload"
        return None, None, "upload"

    elif input_mode == "Record Audio":
        st.caption("Click to start/stop recording (WAV).")
        data = audio_recorder(pause_threshold=3.0)
        if data:
            st.audio(data, format="audio/wav")
            return data, "recording.wav", "record"
        return None, None, "record"

    else:  # Demo
        demo_text, corrected, segments = load_demo_payload()
        st.success("Loaded built-in demo. Click 'Transcribe Audio' to see results.")
        return b"", "demo.wav", "demo"

def main():
    st.set_page_config(page_title="Better Mockingbird", page_icon="🕊️", layout="wide")
    st.title("🕊️ Better Mockingbird")
    st.write("Upload/record audio → Transcribe with Whisper → (optional) Clean up with an LLM.")

    with st.sidebar:
        st.header("API Key Settings")
        use_env = st.checkbox("Use OPENAI_API_KEY from environment", value=True)
        api_key = None if use_env else st.text_input("Paste OpenAI API key", type="password")
        if use_env and os.getenv("OPENAI_API_KEY"):
            api_key = os.getenv("OPENAI_API_KEY")

        st.header("Transcription Engine")
        engine = st.radio("Choose engine:", ["Local Whisper (open-source)", "OpenAI Whisper API"])

        model_size = "base"
        language = ""
        if engine == "Local Whisper (open-source)":
            model_size = st.selectbox("Whisper model size", ["tiny","base","small","medium","large"], index=1)
            language = st.text_input("Language (optional, e.g., 'en')", value="")

        st.header("Error Correction Agent")
        enable_ec = st.checkbox("Enable LLM correction", value=True)
        ec_model = st.selectbox("LLM model", ["gpt-4o-mini","gpt-4o"], index=0)

        st.header("Demo")
        demo_mode = st.toggle("Use built-in demo sample", value=True, help="Try the app without installing Whisper or using API.")

    audio_bytes, uploaded_name, source = file_uploader_or_recorder(has_demo=demo_mode)

    has_audio = audio_bytes is not None
    can_use_api = bool(api_key and api_key.strip())

    if st.button("🚀 Transcribe Audio", type="primary", use_container_width=True):
        # DEMO fast-path
        if source == "demo":
            raw_text, corrected_text, segments = load_demo_payload()
            st.subheader("Step 2: Results (Demo)")
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Raw transcript**")
                st.text_area("raw", value=raw_text, height=300, label_visibility="collapsed")
                save_download_button("Download raw .txt", raw_text.encode("utf-8"), "demo_raw.txt")
            with col2:
                st.markdown("**Corrected transcript**")
                st.text_area("corrected", value=corrected_text, height=300, label_visibility="collapsed")
                save_download_button("Download corrected .txt", corrected_text.encode("utf-8"), "demo_corrected.txt")

            st.markdown("#### Changes (diff)")
            st.caption("Green = insertions, Red = deletions")
            st.markdown("<style>ins { background:#e6ffed; text-decoration:none } del { background:#ffeef0; text-decoration:line-through }</style>", unsafe_allow_html=True)
            st.markdown(diff_html(raw_text, corrected_text), unsafe_allow_html=True)

            srt_text = segments_to_srt(segments)
            save_download_button("Download subtitles (.srt)", srt_text.encode("utf-8"), "demo.srt")
            return

        if not has_audio:
            st.warning("Please upload or record audio (or enable Demo).")
            st.stop()

        # Save temp audio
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
        if enable_ec and can_use_api:
            with st.status("Running Error Correction Agent…", expanded=True) as status:
                try:
                    corrected = run_error_correction_llm(text, api_key, model=ec_model)
                    status.update(label="Correction complete ✅", state="complete")
                except Exception as e:
                    st.warning(f"Correction failed (showing raw transcript instead): {e}")
                    corrected = None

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

        if corrected and corrected.strip() != text.strip():
            st.markdown("#### Changes (diff)")
            st.caption("Green = insertions, Red = deletions")
            st.markdown("<style>ins { background:#e6ffed; text-decoration:none } del { background:#ffeef0; text-decoration:line-through }</style>", unsafe_allow_html=True)
            st.markdown(diff_html(text, corrected), unsafe_allow_html=True)

        if segments:
            try:
                srt_text = segments_to_srt(segments)
                save_download_button("Download subtitles (.srt)", srt_text.encode("utf-8"), (uploaded_name or "audio").rsplit(".",1)[0] + ".srt", mime="text/plain")
            except Exception as e:
                st.warning(f"Couldn't build SRT: {e}")

        # Cleanup
        try: os.remove(audio_path)
        except Exception: pass

if __name__ == "__main__":
    main()
