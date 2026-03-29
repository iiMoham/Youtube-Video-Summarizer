import gradio as gr
import re
from functools import lru_cache
from urllib.parse import urlparse, parse_qs

from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str | None:
    parsed = urlparse(url)

    if parsed.hostname in {"youtu.be"}:
        return parsed.path.lstrip("/").split("/")[0]

    if parsed.hostname in {"www.youtube.com", "youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]

        match = re.match(r"^/(shorts|embed|live)/([^/?&]+)", parsed.path)
        if match:
            return match.group(2)

    match = re.search(r"(?:v=|be/|embed/|shorts/|live/)([A-Za-z0-9_-]{11})", url)
    if match:
        return match.group(1)

    return None


def get_transcript_from_url(url: str, languages=None) -> str:
    video_id = extract_video_id(url)
    if not video_id:
        raise ValueError("Could not extract a valid YouTube video ID from the URL.")

    api = YouTubeTranscriptApi()
    transcript_list = api.list(video_id)

    if languages:
        transcript = transcript_list.find_transcript(languages)
    else:
        transcript = next(iter(transcript_list))

    transcript_data = transcript.fetch()
    return "\n".join(snippet.text for snippet in transcript_data)


@lru_cache(maxsize=1)
def get_summarizer():
    from transformers import pipeline

    return pipeline("summarization", model="sshleifer/distilbart-cnn-6-6")


def summarize_video(youtube_url: str, language_code: str = "en") -> str:
    if not youtube_url or not youtube_url.strip():
        return "Please enter a valid YouTube URL."

    try:
        langs = [language_code.strip()] if language_code and language_code.strip() else None
        transcript_text = get_transcript_from_url(youtube_url.strip(), langs)
    except Exception as e:
        return f"Could not fetch transcript: {e}"

    if not transcript_text.strip():
        return "Transcript was empty."

    try:
        summarizer = get_summarizer()
    except Exception as e:
        return (
            "Failed to load the summarization model. "
            f"Please fix your Python dependencies first. Details: {e}"
        )

    try:
        clipped_text = transcript_text[:4000]
        summarized = summarizer(clipped_text, do_sample=False)
        return summarized[0]["summary_text"]
    except Exception as e:
        return f"Could not summarize transcript: {e}"


demo = gr.Interface(
    fn=summarize_video,
    inputs=[
        gr.Textbox(label="YouTube URL", placeholder="https://www.youtube.com/watch?v=..."),
        gr.Textbox(label="Language code (optional)", value="en"),
    ],
    outputs=gr.Textbox(label="Summary"),
    title="YouTube Summarizer",
    description="Paste a YouTube URL to fetch a transcript and generate a summary.",
)

if __name__ == "__main__":
    demo.launch()
