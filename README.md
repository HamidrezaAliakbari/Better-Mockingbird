
# 🕊️ Better Mockingbird (v2)

A super-simple, **actually working** Streamlit app to turn audio into clean transcripts:

1) **Upload or Record** audio (WAV/MP3/M4A/OGG/WEBM).  
2) **Transcribe** with either **Local Whisper** (open‑source) or **OpenAI Whisper API**.  
3) **Fix errors** with an optional LLM “Error Correction Agent”.  
4) **Export** clean text and **SRT subtitles** (when segments are available).

https://github.com/openai/whisper — model used for local transcription.

---

## ✨ What’s new / better

- **Works offline** with Local Whisper (needs `ffmpeg`).
- **Optional browser recording** (uses `audio-recorder-streamlit`).
- **Side-by-side** raw vs corrected text with a **visual diff**.
- **SRT export** using segment timestamps from Whisper.
- **Quick summary** toggle (GPT-4o‑mini).
- Minimal, reliable dependencies.

---

## 🧱 Requirements

- Python 3.10–3.12
- `ffmpeg` (for local Whisper). Install via:
  - macOS: `brew install ffmpeg`
  - Ubuntu/Debian: `sudo apt-get install ffmpeg`
  - Windows: https://www.gyan.dev/ffmpeg/builds/

Python packages (see `requirements.txt`).

> Your previously uploaded `requirements.txt` had `openai`, `streamlit`, and the Whisper git URL. This update keeps those and adds the audio recorder component so you can capture audio in the browser. fileciteturn0file0

---

## ⚙️ Setup

```bash
# 1) Create & activate a virtual env (recommended)
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate

# 2) Install deps
pip install -r requirements.txt

# 3a) (Optional, for API features) set your key
export OPENAI_API_KEY="sk-..."    # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."

# 3b) Ensure ffmpeg is available for Local Whisper
ffmpeg -version
```

---

## ▶️ Run

```bash
streamlit run Better_Mockingbird.py
```

Open the link Streamlit prints (usually http://localhost:8501).

---

## 🧪 How to use

1. In the sidebar, pick **Local Whisper** (offline) or **OpenAI Whisper API** (online).  
2. Upload a file *or* click **Record Audio**.  
3. Click **Transcribe Audio**.  
4. (Optional) Toggle **Enable LLM correction** to polish the text (needs OpenAI key).  
5. Download the `.txt` and (if available) `.srt` files.

---

## 🔐 Privacy notes

- **Local Whisper** runs entirely on your machine. Audio never leaves your device.
- **OpenAI** options send audio/text to OpenAI for processing. Keys stay client-side in Streamlit.

---

## 🧯 Troubleshooting

- **`ffmpeg` not found** → install it and ensure it’s on your PATH.  
- **CUDA/GPU issues** → Whisper will fall back to CPU.  
- **API errors** → confirm `OPENAI_API_KEY` is set; try `gpt-4o-mini` for correction.  
- **SRT missing** → Only shown when segment timestamps are available (local Whisper).

---

## 📄 License

MIT for this app. Whisper is under its own license in its repo.
