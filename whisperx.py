import os
import re
import io
import sys
import json
import time
import base64
import tempfile
import subprocess
import requests
from datetime import datetime
from faster_whisper import WhisperModel
from openai import OpenAI, OpenAIError
from pydub import AudioSegment

# --- CONFIGURATION ---
DEFAULT_MODEL = "medium"
VERSION = "1.7"
AVAILABLE_MODELS = ["tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3", "large-v3-turbo"]
# API keys: run set_keys.bat (or `python whisperx.py --set-keys`) to store them in whisperx_keys.json
# next to this script. Keys in that file override the values below.
OPENAI_API_KEY = "YOUR_API_KEY_HERE"  # needed for Diarize and GPT Transcribe modes
ELEVENLABS_API_KEY = "YOUR_API_KEY_HERE"  # needed for ElevenLabs mode 'e'
ELEVENLABS_PERSONAL_API_KEY = "YOUR_API_KEY_HERE"  # needed for ElevenLabs mode 'j' (personal key)
KEYS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "whisperx_keys.json")
API_KEY_LABELS = {
    "OPENAI_API_KEY": "OpenAI (modes d and g)",
    "ELEVENLABS_API_KEY": "ElevenLabs (mode e)",
    "ELEVENLABS_PERSONAL_API_KEY": "ElevenLabs personal (mode j)",
}
ELEVENLABS_STT_MODEL = "scribe_v3"  # newest batch Scribe model
ELEVENLABS_STT_MODELS = ["scribe_v3", "scribe_v2", "scribe_v2_medical"]
MAX_CHUNK_SECONDS = 1200  # OpenAI limit is 1500s; use 1200s (20 min) for safety margin
GPT_TRANSCRIBE_CHUNK_SECONDS = 120  # gpt-transcribe returns no timestamps, so chunk length sets log granularity
KNOWN_SPEAKER_FILES = {}  # <-- Saved voice samples for Diarize (2-10 s each, max 4), e.g. {"Trond": r"C:\Whisper\voices\trond.wav"}
GPT_TRANSCRIBE_KEYWORDS = []  # <-- Names/terms always sent to GPT Transcribe, e.g. ["Trond", "EDW"]; more can be added per run
OPENAI_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # OpenAI audio upload limit
MAX_KNOWN_SPEAKERS = 4  # OpenAI limit for known speaker references
VOICE_SAMPLE_SECONDS = (2, 10)  # OpenAI requires each reference clip to be 2-10 s
BACKCHANNEL_WORDS = {"yeah", "yes", "yep", "mm", "mhm", "mm-hmm", "hmm", "uh-huh", "okay", "ok", "right", "exactly", "sure", "oh", "uh", "um", "absolutely"}
BACKCHANNEL_MAX_WORDS = 2  # interjections up to this length are folded into the surrounding turn
WRITE_DETAILED_LOG = False  # True also writes <name>_log.txt with every segment and its exact start/end time
PARAGRAPH_PAUSE_SECONDS = 2.0  # without speakers, a pause this long starts a new paragraph
PARAGRAPH_MAX_SECONDS = 60  # ...and so does the next sentence end once a paragraph is this long
OPENAI_CHUNK_BITRATE = "48k"  # mono 16 kHz speech; ~6 KB/s so a 20 min chunk is ~7 MB
ELEVENLABS_STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"
ELEVENLABS_TIMEOUT = (30, 3600)  # seconds to connect, and to wait for the transcript of a long file
VALID_MODES = ("", "t", "d", "e", "j", "g")
# ---------------------

LOGO = r"""
 __        ___     _                     __  __
 \ \      / / |__ (_)___ _ __   ___ _ __\ \/ /
  \ \ /\ / /| '_ \| / __| '_ \ / _ \ '__|\  /
   \ V  V / | | | | \__ \ |_) |  __/ |   /  \
    \_/\_/  |_| |_|_|___/ .__/ \___|_|  /_/\_\
                        |_|
"""

def load_audio_mono(path):
    """Decode to mono 16 kHz inside ffmpeg so long stereo recordings stay small in memory."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        result = subprocess.run(
            [AudioSegment.converter, "-y", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", "16000", tmp_path],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise ValueError(f"ffmpeg could not decode the file: {result.stderr.strip()}")
        return AudioSegment.from_wav(tmp_path)
    finally:
        os.remove(tmp_path)


def quietest_offset_ms(window, step_ms=100):
    """Offset (ms) of the quietest slice in an audio window, used to cut between words."""
    best_offset, best_rms = 0, None
    for offset in range(0, max(len(window) - step_ms, 1), step_ms):
        rms = window[offset:offset + step_ms].rms
        if best_rms is None or rms < best_rms:
            best_offset, best_rms = offset, rms
    return best_offset + step_ms // 2


def plan_chunks(audio, target_s, search_s=15):
    """Split points as (start_ms, end_ms) pairs, cutting at the quietest moment near each target length."""
    target_ms = target_s * 1000
    search_ms = search_s * 1000
    bounds = []
    start = 0
    while len(audio) - start > target_ms + search_ms:
        window_start = start + target_ms - search_ms
        cut = window_start + quietest_offset_ms(audio[window_start:start + target_ms])
        bounds.append((start, cut))
        start = cut
    bounds.append((start, len(audio)))
    return bounds


def iter_chunks(audio, bounds):
    """Yield (index, total, start_s, end_s, mp3_path) per chunk; the temp file is removed afterwards."""
    for i, (start_ms, end_ms) in enumerate(bounds):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            audio[start_ms:end_ms].export(tmp_path, format="mp3", bitrate=OPENAI_CHUNK_BITRATE)
            size = os.path.getsize(tmp_path)
            if size > OPENAI_MAX_UPLOAD_BYTES:
                raise ValueError(f"Chunk is {size / 1048576:.1f} MB, over the 25 MB upload limit.")
            yield i, len(bounds), start_ms / 1000.0, end_ms / 1000.0, tmp_path
        finally:
            os.remove(tmp_path)


def parse_time(text):
    """Seconds from '83', '83.5', '1:23' or '1:02:03'."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"'{text}' is not a time")
    seconds = 0.0
    for part in parts:
        try:
            seconds = seconds * 60 + float(part)
        except ValueError:
            raise ValueError(f"'{text}' is not a time") from None
    return seconds


def load_voice_sample(ref, audio):
    """Reference clip for one speaker: a short audio file, or START-END seconds inside this recording."""
    ref = ref.strip().strip('"')
    if os.path.isfile(ref):
        clip = load_audio_mono(ref)
    else:
        match = re.match(r"^\s*([\d:.]+)\s*[-\u2013]\s*([\d:.]+)\s*$", ref)
        if not match:
            raise ValueError("expected a file path or START-END in this recording, e.g. 36-44 or 1:05-1:12")
        start, end = parse_time(match.group(1)), parse_time(match.group(2))
        if end <= start or end * 1000 > len(audio):
            raise ValueError(f"{ref} is outside this {len(audio) / 1000:.0f}s recording")
        clip = audio[int(start * 1000):int(end * 1000)]
    seconds = len(clip) / 1000.0
    low, high = VOICE_SAMPLE_SECONDS
    if not low <= seconds <= high:
        raise ValueError(f"the sample is {seconds:.1f}s but must be {low}-{high}s")
    return clip


def clip_to_data_url(clip):
    buf = io.BytesIO()
    clip.export(buf, format="wav")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def ask_known_speakers(audio):
    """Saved voice samples plus any added now. Returns (names, data_urls) for the diarize request."""
    names, refs = [], []

    for name, path in KNOWN_SPEAKER_FILES.items():
        if len(names) >= MAX_KNOWN_SPEAKERS:
            break
        try:
            refs.append(clip_to_data_url(load_voice_sample(path, audio)))
            names.append(name)
            print(f"Using saved voice sample for {name}.")
        except ValueError as e:
            print(f"Skipping saved voice sample for {name}: {e}")

    if len(names) < MAX_KNOWN_SPEAKERS:
        low, high = VOICE_SAMPLE_SECONDS
        print(f"\nKnown speakers (optional, up to {MAX_KNOWN_SPEAKERS}): give a name and a {low}-{high}s sample of only that person")
        print("  so their name is used as the label across the whole file. Press Enter to skip.")
        while len(names) < MAX_KNOWN_SPEAKERS:
            name = input("  Speaker name (Enter to finish): ").strip()
            if not name:
                break
            if name in names:
                print(f"  {name} is already added.")
                continue
            ref = input(f"  Sample for {name} (file path, or START-END in this recording e.g. 36-44 or 1:05-1:12): ")
            try:
                refs.append(clip_to_data_url(load_voice_sample(ref, audio)))
                names.append(name)
            except ValueError as e:
                print(f"  Not added: {e}")

    return names, refs


def tidy_turns(segments):
    """Speaker turns for the transcript: drop short 'yeah'/'mm-hmm' interjections that sit inside someone
    else's turn, drop empty segments, and join consecutive segments from the same speaker."""
    items = [(seg.get("speaker", "Unknown"), seg.get("text", "").strip(), seg.get("start")) for seg in segments]
    items = [(speaker, text, start) for speaker, text, start in items if text]

    def is_backchannel(text):
        words = re.findall(r"[\w'-]+", text.lower())
        return 0 < len(words) <= BACKCHANNEL_MAX_WORDS and all(w in BACKCHANNEL_WORDS for w in words)

    backchannel = [is_backchannel(text) for _, text, _ in items]

    # nearest non-interjection neighbour on each side of every item
    prev_real, last = [], None
    for i in range(len(items)):
        prev_real.append(last)
        if not backchannel[i]:
            last = i
    next_real, nxt = [None] * len(items), None
    for i in range(len(items) - 1, -1, -1):
        next_real[i] = nxt
        if not backchannel[i]:
            nxt = i

    turns = []
    for i, (speaker, text, start) in enumerate(items):
        if backchannel[i]:
            p, n = prev_real[i], next_real[i]
            if p is not None and n is not None and items[p][0] == items[n][0] != speaker:
                continue
        if turns and turns[-1][1] == speaker:
            turns[-1][2] += " " + text
        else:
            turns.append([start, speaker, text])
    return [tuple(turn) for turn in turns]


def build_paragraphs(pieces):
    """Paragraphs for transcripts without speakers, from (start, end, text) pieces: a new paragraph
    after a pause, or once a paragraph runs past PARAGRAPH_MAX_SECONDS and a sentence ends."""
    paragraphs = []
    for start, end, text in pieces:
        text = text.strip()
        if not text:
            continue
        if paragraphs:
            last = paragraphs[-1]
            pause = start is not None and last[1] is not None and start - last[1] >= PARAGRAPH_PAUSE_SECONDS
            too_long = start is not None and last[0] is not None and start - last[0] >= PARAGRAPH_MAX_SECONDS
            if not pause and not (too_long and last[2].endswith((".", "?", "!"))):
                last[1] = end
                last[2] += " " + text
                continue
        paragraphs.append([start, end, text])
    return [(start, None, text) for start, _, text in paragraphs]


def format_clock(seconds):
    seconds = int(seconds or 0)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def write_transcript(file_base, header, turns, sections=(), log_lines=None):
    """Write the one transcript file: a header of (label, value) pairs, then (start, speaker, text)
    turns, then optional (title, body) sections. Also writes the detailed log when WRITE_DETAILED_LOG
    is on. Returns the paths written."""
    header = [(label, value) for label, value in header if value not in (None, "", [])]
    width = max(len(label) for label, _ in header) + 2
    lines = ["TRANSCRIPT"]
    lines += [f"{label + ':':<{width}}{value}" for label, value in header]
    lines += ["", "-" * 50, ""]
    for start, speaker, text in turns:
        stamp = f"[{format_clock(start)}]" if start is not None else ""
        heading = " ".join(part for part in (stamp, f"{speaker}:" if speaker else "") if part)
        if heading:
            lines.append(heading)
        lines += [text, ""]
    for title, body in sections:
        if body:
            lines += ["-" * 50, "", title.upper(), "", body.rstrip(), ""]

    # Never overwrite an earlier result: add -2, -3, ... to the name
    base, n = file_base, 1
    while os.path.exists(base + "_transcript.txt"):
        n += 1
        base = f"{file_base}-{n}"
    paths = [base + "_transcript.txt"]
    with open(paths[0], "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    if WRITE_DETAILED_LOG and log_lines:
        paths.append(base + "_log.txt")
        with open(paths[1], "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines) + "\n")
    return paths


def speakers_in(turns):
    """Speaker names in order of first appearance."""
    seen = []
    for _, speaker, _ in turns:
        if speaker and speaker not in seen:
            seen.append(speaker)
    return ", ".join(seen)


def print_done(start_time, paths):
    print("-" * 50)
    print(f"DONE! ({time.time() - start_time:.1f}s)")
    for i, path in enumerate(paths, 1):
        print(f"{i}. {os.path.basename(path)}")


def read_keys_file():
    if not os.path.exists(KEYS_FILE):
        return {}
    with open(KEYS_FILE, encoding="utf-8") as f:
        return json.load(f)


def load_api_keys():
    """Override the key constants with any keys stored in KEYS_FILE."""
    try:
        stored = read_keys_file()
    except (OSError, ValueError) as e:
        print(f"Warning: could not read {os.path.basename(KEYS_FILE)}: {e}")
        return
    for name in API_KEY_LABELS:
        if stored.get(name):
            globals()[name] = stored[name]


def mask_key(key):
    if not key or key == "YOUR_API_KEY_HERE":
        return "not set"
    return f"set (...{key[-4:]})"


def set_keys():
    """Interactive prompt to paste API keys into KEYS_FILE."""
    load_api_keys()
    try:
        stored = read_keys_file()
    except (OSError, ValueError):
        stored = {}
    names = list(API_KEY_LABELS)
    while True:
        print(f"\nAPI keys (stored in {KEYS_FILE}):")
        for i, name in enumerate(names, 1):
            print(f"   [{i}] {API_KEY_LABELS[name]:<32} {mask_key(globals()[name])}")
        choice = input("Which key to set? [1-3, Enter = done]: ").strip()
        if choice == "":
            break
        if not (choice.isdigit() and 1 <= int(choice) <= len(names)):
            print("Invalid selection.")
            continue
        name = names[int(choice) - 1]
        key = input(f"Paste the {API_KEY_LABELS[name]} key (Enter = keep current): ").strip().strip('"')
        if not key:
            continue
        stored[name] = key
        globals()[name] = key
        with open(KEYS_FILE, "w", encoding="utf-8") as f:
            json.dump(stored, f, indent=2)
        # Clear the screen so the pasted key does not stay visible
        os.system("cls" if os.name == "nt" else "clear")
        print(f"Saved {API_KEY_LABELS[name]} key {mask_key(key)}.")


def main():
    load_api_keys()
    print(LOGO)
    print(f"  Version {VERSION}")
    print("  Created by Jeppe Sverdrup")
    print()

    model = None
    model_size = None

    while True:
        # 1. Get the file
        user_input = input("\nDrag and drop an audio file here (or type 'exit'): ").strip().strip('"')
        
        if user_input.lower() in ["exit", "quit"]:
            break

        if not os.path.exists(user_input):
            print("Error: File not found!")
            continue

        # 2. The Toggle: Ask for mode
        print("\nChoose Mode:")
        print("   [Enter] = Transcribe (Keep original language)")
        print("   [  t  ] = Translate (Audio -> English Text)")
        print("   [  d  ] = Diarize (Identify speakers via OpenAI API)")
        print("   [  e  ] = ElevenLabs Scribe (Advanced STT via ElevenLabs API)")
        print("   [  j  ] = ElevenLabs Scribe on the personal ElevenLabs key")
        print("   [  g  ] = GPT Transcribe (Cloud STT via OpenAI API, no speakers)")
        mode_input = input("Selection: ").strip().lower()
        while mode_input not in VALID_MODES:
            mode_input = input(f"Unknown mode '{mode_input}'. Selection (Enter, t, d, e, j or g): ").strip().lower()

        try:
            if mode_input == 'd':
                # --- Diarization via OpenAI API ---
                if OPENAI_API_KEY == "YOUR_API_KEY_HERE":
                    print("\nError: OpenAI API key not configured!")
                    print("Run set_keys.bat to add your OpenAI key (needed for diarization).")
                    continue

                print(f"\n---> Diarizing '{os.path.basename(user_input)}' via OpenAI API...")
                start_time = time.time()

                client = OpenAI(api_key=OPENAI_API_KEY)

                # Decode, then split at quiet points into compressed chunks that fit the upload limit
                try:
                    audio = load_audio_mono(user_input)
                except ValueError as e:
                    print(f"\nError: {e}")
                    continue
                audio_duration_s = len(audio) / 1000.0
                bounds = plan_chunks(audio, MAX_CHUNK_SECONDS)

                speaker_kwargs = {}
                known_names, known_refs = ask_known_speakers(audio)
                if known_names:
                    speaker_kwargs = {"known_speaker_names": known_names, "known_speaker_references": known_refs}
                start_time = time.time()

                if len(bounds) == 1:
                    print(f"Audio duration: {audio_duration_s:.0f}s (within API limit)")
                else:
                    print(f"Audio duration: {audio_duration_s:.0f}s (exceeds API limit of {MAX_CHUNK_SECONDS}s)")
                    print(f"Splitting into {len(bounds)} chunks of ~{MAX_CHUNK_SECONDS}s each...")

                all_segments = []

                try:
                    for i, total, chunk_start_s, chunk_end_s, tmp_path in iter_chunks(audio, bounds):
                        if total > 1:
                            print(f"\n  Chunk {i + 1}/{total} [{chunk_start_s:.0f}s - {chunk_end_s:.0f}s]...", end=" ", flush=True)

                        with open(tmp_path, "rb") as audio_file:
                            transcript = client.audio.transcriptions.create(
                                file=audio_file,
                                model="gpt-4o-transcribe-diarize",
                                response_format="diarized_json",
                                chunking_strategy="auto",
                                **speaker_kwargs,
                            )

                        chunk_segments = transcript.to_dict().get("segments", [])

                        # Offset timestamps to reflect position in the full audio
                        for seg in chunk_segments:
                            seg["start"] = seg.get("start", 0) + chunk_start_s
                            seg["end"] = seg.get("end", 0) + chunk_start_s
                            all_segments.append(seg)

                        if total > 1:
                            print(f"OK ({len(chunk_segments)} segments)")
                except (OpenAIError, ValueError) as e:
                    print(f"\nError from OpenAI API: {e}")
                    continue

                print()

                print("-" * 50)
                log_lines = []
                for seg in all_segments:
                    timestamp = f"[{seg.get('start', 0):.2f}s -> {seg.get('end', 0):.2f}s]"
                    line = f"{seg.get('speaker', 'Unknown')} {timestamp} {seg.get('text', '').strip()}"
                    log_lines.append(line)
                    print(f"  {line}")

                # Interjections are folded into the surrounding turn
                turns = tidy_turns(all_segments)
                header = [
                    ("Source", os.path.basename(user_input)),
                    ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
                    ("Mode", "Diarize (d) - OpenAI gpt-4o-transcribe-diarize"),
                    ("Duration", format_clock(audio_duration_s)),
                    ("Speakers", speakers_in(turns)),
                    ("Voice samples", ", ".join(known_names)),
                    ("Settings", f"{len(bounds)} chunk(s) of up to {MAX_CHUNK_SECONDS // 60} min" if len(bounds) > 1 else ""),
                    ("Took", f"{time.time() - start_time:.0f}s"),
                ]
                paths = write_transcript(f"{user_input}_diarize", header, turns, log_lines=log_lines)
                print_done(start_time, paths)

            elif mode_input == 'g':
                # --- GPT Transcribe via OpenAI API ---
                if OPENAI_API_KEY == "YOUR_API_KEY_HERE":
                    print("\nError: OpenAI API key not configured!")
                    print("Run set_keys.bat to add your OpenAI key (needed for GPT Transcribe).")
                    continue

                # Key terms keep names and jargon spelled the same in every chunk
                keywords = list(GPT_TRANSCRIBE_KEYWORDS)
                default_note = f"Enter to use the {len(keywords)} default(s)" if keywords else "Enter to skip"
                terms = input(f"\nKey terms/names to boost (comma-separated, {default_note}): ").strip()
                keywords += [t.strip() for t in terms.split(",") if t.strip()]
                extra_body = {"keywords": keywords} if keywords else None

                print(f"\n---> Transcribing '{os.path.basename(user_input)}' via OpenAI gpt-transcribe...")
                if keywords:
                    print(f"Using {len(keywords)} key term(s).")
                start_time = time.time()

                client = OpenAI(api_key=OPENAI_API_KEY)

                try:
                    audio = load_audio_mono(user_input)
                except ValueError as e:
                    print(f"\nError: {e}")
                    continue
                bounds = plan_chunks(audio, GPT_TRANSCRIBE_CHUNK_SECONDS)
                print(f"Audio duration: {len(audio) / 1000.0:.0f}s, sending {len(bounds)} chunk(s) of ~{GPT_TRANSCRIBE_CHUNK_SECONDS}s...")

                # gpt-transcribe returns text only (no timestamps), so the log is timestamped per chunk
                chunk_results = []
                languages = []

                try:
                    for i, total, chunk_start_s, chunk_end_s, tmp_path in iter_chunks(audio, bounds):
                        print(f"  Chunk {i + 1}/{total} [{chunk_start_s:.0f}s - {chunk_end_s:.0f}s]...", end=" ", flush=True)

                        with open(tmp_path, "rb") as audio_file:
                            transcript = client.audio.transcriptions.create(
                                file=audio_file,
                                model="gpt-transcribe",
                                response_format="json",
                                extra_body=extra_body,
                            )

                        result = transcript.to_dict()
                        chunk_results.append((chunk_start_s, chunk_end_s, result.get("text", "").strip()))
                        for lang in result.get("languages") or []:
                            code = lang.get("code")
                            if code and code not in languages:
                                languages.append(code)
                        print("OK")
                except (OpenAIError, ValueError) as e:
                    print(f"\nError from OpenAI API: {e}")
                    continue

                if languages:
                    print(f"Detected language(s): {', '.join(code.upper() for code in languages)}")
                print("-" * 50)
                log_lines = []
                for start, end, text in chunk_results:
                    line = f"[{start:.2f}s -> {end:.2f}s] {text}"
                    log_lines.append(line)
                    print(f"  {line}")

                # One paragraph per chunk (gpt-transcribe gives no timestamps inside a chunk)
                turns = [(start, None, text) for start, _, text in chunk_results if text]
                header = [
                    ("Source", os.path.basename(user_input)),
                    ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
                    ("Mode", "GPT Transcribe (g) - OpenAI gpt-transcribe"),
                    ("Language", ", ".join(code.upper() for code in languages)),
                    ("Duration", format_clock(len(audio) / 1000.0)),
                    ("Settings", f"key terms: {', '.join(keywords)}" if keywords else ""),
                    ("Took", f"{time.time() - start_time:.0f}s"),
                ]
                paths = write_transcript(f"{user_input}_gpt-transcribe", header, turns, log_lines=log_lines)
                print_done(start_time, paths)

            elif mode_input in ('e', 'j'):
                # --- ElevenLabs Scribe STT ('j' = same flow on the personal key) ---
                el_key_name = "ELEVENLABS_PERSONAL_API_KEY" if mode_input == 'j' else "ELEVENLABS_API_KEY"
                el_api_key = ELEVENLABS_PERSONAL_API_KEY if mode_input == 'j' else ELEVENLABS_API_KEY
                if el_api_key == "YOUR_API_KEY_HERE":
                    print("\nError: ElevenLabs API key not configured!")
                    print(f"Run set_keys.bat to add the {API_KEY_LABELS[el_key_name]} key.")
                    continue

                print("\nElevenLabs Scribe Options:")
                print(f"   [1] Fast track ({ELEVENLABS_STT_MODEL}, English, diarize, clean, word timestamps)")
                print("   [2] Custom (configure all available Scribe options)")
                el_choice = input("Selection [1-2, Enter=1]: ").strip()
                if el_choice == "":
                    el_choice = "1"

                # Defaults
                el_model_id = ELEVENLABS_STT_MODEL
                el_diarize = False
                el_num_speakers = None
                el_diarization_threshold = None
                el_tag_events = True
                el_no_verbatim = False
                el_entity_detection = None
                el_entity_redaction = None
                el_entity_redaction_mode = None
                el_language = None
                el_secondary_languages = []
                el_numbers_format = None
                el_keyterms = None
                el_timestamps = "word"
                el_temperature = None
                el_seed = None
                el_use_multi_channel = False
                el_multichannel_style = None
                el_detect_speaker_roles = False
                el_use_speaker_library = False
                el_infer_speaker_names = False
                el_transcript_edit = None
                el_additional_formats = []
                el_enable_logging = True

                if el_choice == "1":
                    el_language = "en"
                    el_diarize = True
                    el_no_verbatim = True
                    el_tag_events = False
                    el_timestamps = "word"
                    print("Fast track enabled: English, diarization with auto speakers, filler removal, no event tags, word timestamps.")
                elif el_choice == "2":
                    # Custom configuration
                    model_choice = input(f"Model ({'/'.join(ELEVENLABS_STT_MODELS)}) [{ELEVENLABS_STT_MODEL}]: ").strip().lower()
                    if model_choice in ELEVENLABS_STT_MODELS:
                        el_model_id = model_choice
                    is_v3 = el_model_id == "scribe_v3"

                    lang = input("Language code (e.g. 'en', 'no', or Enter for auto-detect): ").strip()
                    if lang:
                        el_language = lang

                    if is_v3:
                        secondary = input("Secondary language codes, comma-separated (e.g. 'en,sv', or Enter to skip): ").strip()
                        el_secondary_languages = [c.strip() for c in secondary.split(",") if c.strip()]

                        numbers = input("Numbers as digits or words (digits/words, Enter = model decides): ").strip().lower()
                        if numbers in ("digits", "words"):
                            el_numbers_format = numbers

                    ts = input("Timestamp granularity (word/character/none) [word]: ").strip().lower()
                    if ts in ("character", "none"):
                        el_timestamps = ts

                    if input("Enable diarization? (y/N): ").strip().lower() == 'y':
                        el_diarize = True
                        speakers = input("  Max speakers 1-32 (Enter for auto): ").strip()
                        if speakers.isdigit() and 1 <= int(speakers) <= 32:
                            el_num_speakers = int(speakers)
                        else:
                            threshold = input("  Diarization threshold 0.1-0.4, higher = fewer speakers (Enter for API default): ").strip()
                            try:
                                threshold_value = float(threshold)
                                if 0.1 <= threshold_value <= 0.4:
                                    el_diarization_threshold = threshold_value
                            except ValueError:
                                pass

                        print("  Speaker labels:")
                        print("     [Enter] = speaker_0, speaker_1, ...")
                        print("     [  n  ] = Infer real names from the conversation")
                        print("     [  r  ] = Roles: agent/customer (+10% cost)")
                        print("     [  l  ] = Match voices in your ElevenLabs speaker library")
                        label_choice = input("  Selection: ").strip().lower()
                        if label_choice == 'n':
                            el_infer_speaker_names = True
                        elif label_choice == 'r':
                            el_detect_speaker_roles = True
                        elif label_choice == 'l':
                            el_use_speaker_library = True

                    if input("Use multi-channel transcription, one speaker per channel? (y/N): ").strip().lower() == 'y':
                        el_use_multi_channel = True
                        style = input("  Output style (separate/combined) [separate]: ").strip().lower()
                        if style == "combined":
                            if el_timestamps == "none":
                                print("  Combined output needs timestamps; using separate.")
                            else:
                                el_multichannel_style = "combined"
                        if el_detect_speaker_roles:
                            print("  Speaker-role detection is not available with multi-channel; disabling speaker roles.")
                            el_detect_speaker_roles = False

                    if input("Remove filler words, false starts and non-speech sounds? (y/N): ").strip().lower() == 'y':
                        el_no_verbatim = True

                    if input("Tag audio events (laughter, applause, etc.)? (Y/n): ").strip().lower() == 'n':
                        el_tag_events = False

                    if el_multichannel_style == "combined":
                        print("Entity detection is not available with combined multi-channel output; skipping.")
                    else:
                        entity_detection = input("Entity detection (all/pii/phi/pci/other/offensive_language, or Enter for none): ").strip()
                        if entity_detection:
                            el_entity_detection = entity_detection
                            entity_redaction = input("Entity redaction (same scope, or Enter for detect only): ").strip()
                            if entity_redaction:
                                el_entity_redaction = entity_redaction
                                redaction_mode = input("Redaction mode (redacted/entity_type/enumerated_entity_type) [enumerated_entity_type]: ").strip()
                                if redaction_mode in ("redacted", "entity_type", "enumerated_entity_type"):
                                    el_entity_redaction_mode = redaction_mode
                                if el_infer_speaker_names:
                                    print("Speaker-name inference is not available with redaction; disabling it.")
                                    el_infer_speaker_names = False

                    terms = input("Key terms to boost, comma-separated (+20% cost, or Enter to skip): ").strip()
                    if terms:
                        el_keyterms = [t.strip() for t in terms.split(",") if t.strip()][:1000]

                    if el_entity_detection or el_use_multi_channel:
                        pass  # transcript_edit cannot be combined with entities or multi-channel
                    else:
                        edit = input("Edit instruction for the transcript, e.g. 'fix the spelling of names' (+30% cost, Enter to skip): ").strip()
                        if edit:
                            el_transcript_edit = edit[:2000]

                    formats = input("Extra export files, comma-separated (srt/txt/docx/pdf/html/segmented_json, Enter for none): ").strip().lower()
                    for fmt in [f.strip() for f in formats.split(",") if f.strip()]:
                        if fmt in ("srt", "txt", "docx", "pdf", "html", "segmented_json"):
                            el_additional_formats.append({"format": fmt})
                        else:
                            print(f"  Unknown export format '{fmt}', skipping.")
                    if el_additional_formats and not (el_diarize and el_timestamps != "none"):
                        # The API rejects export formats unless diarization and timestamps are on
                        print("  Export files need diarization and timestamps; turning both on.")
                        el_diarize = True
                        if el_timestamps == "none":
                            el_timestamps = "word"

                    temperature = input("Temperature 0-2 (Enter for API default): ").strip()
                    try:
                        temperature_value = float(temperature)
                        if 0 <= temperature_value <= 2:
                            el_temperature = temperature_value
                    except ValueError:
                        pass

                    seed = input("Seed 0-2147483647 (Enter for none): ").strip()
                    if seed.isdigit() and 0 <= int(seed) <= 2147483647:
                        el_seed = int(seed)

                    if input("Enable ElevenLabs logging/storage? (Y/n): ").strip().lower() == 'n':
                        el_enable_logging = False
                else:
                    print("Invalid selection. Using fast track.")
                    el_language = "en"
                    el_diarize = True
                    el_no_verbatim = True
                    el_tag_events = False
                    el_timestamps = "word"

                # Build the request
                print(f"\n---> Transcribing '{os.path.basename(user_input)}' via ElevenLabs {el_model_id}...")
                start_time = time.time()

                headers = {"xi-api-key": el_api_key}
                # List of tuples so list parameters can repeat the same field name
                data = [("model_id", el_model_id),
                        ("tag_audio_events", str(el_tag_events).lower()),
                        ("timestamps_granularity", el_timestamps)]

                if el_diarize:
                    data.append(("diarize", "true"))
                if el_num_speakers:
                    data.append(("num_speakers", str(el_num_speakers)))
                if el_diarization_threshold is not None:
                    data.append(("diarization_threshold", str(el_diarization_threshold)))
                if el_detect_speaker_roles:
                    data.append(("detect_speaker_roles", "true"))
                if el_use_speaker_library:
                    data.append(("use_speaker_library", "true"))
                if el_infer_speaker_names:
                    data.append(("infer_speaker_names", "true"))
                if el_no_verbatim:
                    data.append(("no_verbatim", "true"))
                if el_language:
                    data.append(("language_code", el_language))
                for code in el_secondary_languages:
                    data.append(("secondary_language_codes", code))
                if el_numbers_format:
                    data.append(("numbers_format", el_numbers_format))
                if el_entity_detection:
                    data.append(("entity_detection", el_entity_detection))
                if el_entity_redaction:
                    data.append(("entity_redaction", el_entity_redaction))
                if el_entity_redaction_mode:
                    data.append(("entity_redaction_mode", el_entity_redaction_mode))
                if el_temperature is not None:
                    data.append(("temperature", str(el_temperature)))
                if el_seed is not None:
                    data.append(("seed", str(el_seed)))
                if el_use_multi_channel:
                    data.append(("use_multi_channel", "true"))
                if el_multichannel_style:
                    data.append(("multichannel_output_style", el_multichannel_style))
                if el_transcript_edit:
                    data.append(("transcript_edit", el_transcript_edit))
                if el_additional_formats:
                    data.append(("additional_formats", json.dumps(el_additional_formats)))
                for term in el_keyterms or []:
                    data.append(("keyterms", term))

                with open(user_input, "rb") as audio_file:
                    files = {"file": (os.path.basename(user_input), audio_file)}
                    params = {"enable_logging": str(el_enable_logging).lower()}
                    response = requests.post(ELEVENLABS_STT_URL, headers=headers, params=params, data=data, files=files,
                                             timeout=ELEVENLABS_TIMEOUT)

                if response.status_code != 200:
                    print(f"\nError from ElevenLabs API ({response.status_code}):")
                    print(response.text)
                    continue

                result = response.json()

                transcripts = result.get("transcripts")
                if transcripts:
                    transcript_items = transcripts.items() if isinstance(transcripts, dict) else enumerate(transcripts)
                    channel_texts = []
                    combined_words = []
                    combined_entities = []
                    language = "unknown"
                    lang_prob = 0

                    for channel, transcript in transcript_items:
                        channel = transcript.get("channel_index", channel)
                        channel_label = f"channel_{channel}"
                        channel_text = transcript.get("text", "")
                        if channel_text:
                            channel_texts.append(f"{channel_label}: {channel_text}")

                        if language == "unknown":
                            language = transcript.get("language_code", "unknown")
                            lang_prob = transcript.get("language_probability", 0)

                        for word in transcript.get("words") or []:
                            word["channel_index"] = channel
                            combined_words.append(word)

                        combined_entities.extend(transcript.get("entities") or [])

                    combined_words.sort(key=lambda word: (word.get("start", 0), word.get("end", 0)))
                    result["language_code"] = language
                    result["language_probability"] = lang_prob
                    result["text"] = "\n\n".join(channel_texts)
                    result["words"] = combined_words
                    result["entities"] = combined_entities

                # Extract data
                language = result.get("language_code", "unknown")
                lang_prob = result.get("language_probability", 0)
                text = result.get("text", "")
                words = result.get("words") or []
                entities = result.get("entities") or []
                speaker_names = result.get("speaker_names") or {}

                # Label each word with its speaker: inferred name, else channel, else the API's speaker_id
                for w in words:
                    speaker = w.get("speaker_id")
                    if speaker is None and w.get("channel_index") is not None:
                        speaker = f"channel_{w['channel_index']}"
                    w["speaker_id"] = speaker_names.get(speaker, speaker) if speaker else "Unknown"

                # Determine output suffix
                suffix_parts = ["elevenlabs"]
                if el_diarize:
                    suffix_parts.append("diarize")
                if el_entity_redaction:
                    suffix_parts.append("redacted")
                file_base = f"{user_input}_{'_'.join(suffix_parts)}"

                print(f"Detected language: {language.upper()} (Confidence: {lang_prob:.2f})")
                print("-" * 50)

                log_lines = []
                if (el_diarize or el_use_multi_channel) and words:
                    # Group words into speaker segments, then tidy them into turns
                    segments = []
                    for w in words:
                        if w.get("type") == "spacing":
                            continue
                        if not segments or segments[-1]["speaker"] != w["speaker_id"]:
                            segments.append({"speaker": w["speaker_id"], "start": w.get("start"), "end": w.get("end"), "words": []})
                        segments[-1]["words"].append(w.get("text", ""))
                        segments[-1]["end"] = w.get("end")
                    for seg in segments:
                        seg["text"] = " ".join(seg.pop("words")).strip()
                        line = f"{seg['speaker']} [{seg['start'] or 0:.2f}s -> {seg['end'] or 0:.2f}s] {seg['text']}"
                        log_lines.append(line)
                        print(f"  {line}")
                    turns = tidy_turns(segments)
                elif words:
                    # No speakers: paragraphs from the word timings
                    pieces = []
                    for w in words:
                        if w.get("type") == "spacing":
                            continue
                        pieces.append((w.get("start"), w.get("end"), w.get("text", "")))
                        log_lines.append(f"[{w.get('start') or 0:.2f}s -> {w.get('end') or 0:.2f}s] {w.get('text', '')}")
                    turns = build_paragraphs(pieces)
                    for _, _, paragraph in turns:
                        print(f"  {paragraph}")
                else:
                    turns = [(None, None, text.strip())] if text.strip() else []
                    print(text)

                sections = []
                if entities:
                    print(f"\n  Entities detected: {len(entities)}")
                    for ent in entities[:10]:
                        print(f"    [{ent.get('entity_type', '?')}] \"{ent.get('text', '')}\"")
                    if len(entities) > 10:
                        print(f"    ... and {len(entities) - 10} more")
                    sections.append(("Detected entities", "\n".join(f"{ent.get('entity_type', '?')}: {ent.get('text', '')}" for ent in entities)))

                edited = result.get("edited_transcript")
                if edited and edited.get("kind") == "transcript":
                    sections.append((f"Edited transcript ({el_transcript_edit})", edited.get("edited_text", "")))
                elif edited:
                    print(f"\n  Transcript edit failed: {edited.get('message', edited.get('error_type', 'unknown error'))}")

                settings = []
                if el_diarize:
                    settings.append(f"diarize ({el_num_speakers} speakers)" if el_num_speakers else "diarize")
                if el_detect_speaker_roles:
                    settings.append("speaker roles")
                if el_infer_speaker_names:
                    settings.append("inferred speaker names")
                if el_use_speaker_library:
                    settings.append("speaker library")
                if el_use_multi_channel:
                    settings.append(f"multi-channel ({el_multichannel_style or 'separate'})")
                if el_no_verbatim:
                    settings.append("filler removal")
                if not el_tag_events:
                    settings.append("no event tags")
                if el_secondary_languages:
                    settings.append(f"also {', '.join(el_secondary_languages)}")
                if el_numbers_format:
                    settings.append(f"numbers as {el_numbers_format}")
                if el_entity_redaction:
                    settings.append(f"redacted: {el_entity_redaction}")
                if el_keyterms:
                    settings.append(f"key terms: {', '.join(el_keyterms)}")

                last_end = max((w.get("end") or 0 for w in words), default=0)
                header = [
                    ("Source", os.path.basename(user_input)),
                    ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
                    ("Mode", f"ElevenLabs Scribe ({mode_input}) - {el_model_id}"),
                    ("Language", f"{language.upper()} ({lang_prob:.2f})"),
                    ("Duration", format_clock(result.get("audio_duration_secs") or last_end)),
                    ("Speakers", speakers_in(turns)),
                    ("Settings", ", ".join(settings)),
                    ("Took", f"{time.time() - start_time:.0f}s"),
                ]
                paths = write_transcript(file_base, header, turns, sections, log_lines)

                file_base = paths[0][:-len("_transcript.txt")]  # same -N suffix as the transcript
                for export in result.get("additional_formats") or []:
                    file_export = f"{file_base}.{export.get('file_extension') or export.get('requested_format', 'out')}"
                    content = export.get("content", "")
                    if export.get("is_base64_encoded"):
                        with open(file_export, "wb") as f_export:
                            f_export.write(base64.b64decode(content))
                    else:
                        with open(file_export, "w", encoding="utf-8") as f_export:
                            f_export.write(content)
                    paths.append(file_export)

                print_done(start_time, paths)

            else:
                # --- Local Whisper transcribe/translate ---
                # Load model on first use
                if model is None:
                    print("\nAvailable models:")
                    for i, name in enumerate(AVAILABLE_MODELS, 1):
                        default_tag = " (default)" if name == DEFAULT_MODEL else ""
                        print(f"  [{i}] {name}{default_tag}")

                    model_input = input(f"\nSelect model [1-{len(AVAILABLE_MODELS)}] or Enter for default: ").strip()

                    if model_input == "":
                        model_size = DEFAULT_MODEL
                    elif model_input.isdigit() and 1 <= int(model_input) <= len(AVAILABLE_MODELS):
                        model_size = AVAILABLE_MODELS[int(model_input) - 1]
                    else:
                        print(f"Invalid selection. Using default ({DEFAULT_MODEL}).")
                        model_size = DEFAULT_MODEL

                    print(f"\n--- Loading {model_size} Model (CPU) ---")
                    model = WhisperModel(model_size, device="cpu", compute_type="int8")
                    print("Model loaded.\n")

                if mode_input == 't':
                    current_task = "translate"
                    print(f"\n---> Translating '{os.path.basename(user_input)}' into ENGLISH...")
                else:
                    current_task = "transcribe"
                    print(f"\n---> Transcribing '{os.path.basename(user_input)}' in ORIGINAL language...")

                start_time = time.time()

                # The Work
                # We allow auto-detection of language by not setting 'language=' explicitly
                segments, info = model.transcribe(
                    user_input,
                    beam_size=5,
                    task=current_task,
                    vad_filter=True,  # skip silence: faster, and no invented text in quiet parts
                    word_timestamps=True,  # keeps segment times accurate around skipped silence
                )

                print(f"Detected language: {info.language.upper()} (Confidence: {info.language_probability:.2f})")
                print("-" * 50)

                pieces, log_lines = [], []
                for segment in segments:  # generator: transcription happens while iterating
                    text = segment.text.strip()
                    pieces.append((segment.start, segment.end, text))
                    log_lines.append(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {text}")
                    print(text)

                language = f"{info.language.upper()} ({info.language_probability:.2f})"
                header = [
                    ("Source", os.path.basename(user_input)),
                    ("Created", datetime.now().strftime("%Y-%m-%d %H:%M")),
                    ("Mode", f"{'Translate (t)' if current_task == 'translate' else 'Transcribe (Enter)'} - local Whisper {model_size}"),
                    ("Language", f"{language}, translated to EN" if current_task == "translate" else language),
                    ("Duration", format_clock(info.duration)),
                    ("Took", f"{time.time() - start_time:.0f}s"),
                ]
                paths = write_transcript(f"{user_input}_{current_task}", header, build_paragraphs(pieces), log_lines=log_lines)
                print_done(start_time, paths)
        except KeyboardInterrupt:
            print("\nStopped this file (Ctrl+C). Ready for the next one.")
        except Exception as e:
            print(f"\nError: {type(e).__name__}: {e}")
            print("This file was not finished. Ready for the next one.")

if __name__ == "__main__":
    if "--set-keys" in sys.argv:
        set_keys()
    else:
        main()
