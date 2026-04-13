import os
import re
import json
import time
import random
from pathlib import Path
from yt_dlp import YoutubeDL
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    RequestBlocked
)

from project_path import get_project_root

# ----------------------------
# Config
# ----------------------------
CHANNEL_PLAYLISTS_URL = "https://www.youtube.com/@SciShowKids/playlists"  # SciShow Kids channel playlists URL

DATA_DIR = get_project_root() / "data"

RAW_DIR = DATA_DIR / "raw_transcripts"
TEXT_DIR = DATA_DIR / "text_for_embedding"
RAW_DIR.mkdir(parents=True, exist_ok=True)
TEXT_DIR.mkdir(parents=True, exist_ok=True)

# Cache the video IDs to avoid re-fetching
CACHE_DIR = DATA_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_CACHE_FILE = CACHE_DIR / "video_ids.json"
VIDEOS_WITH_NO_TRANSCRIPT_FILE = CACHE_DIR / "no_transcript_videos.json"

# ----------------------------
# Step 1: Get playlist IDs and titles from channel
# ----------------------------
def get_playlists(channel_url: str):
    ydl_opts = {
        'quiet': True,
        'ignoreerrors': True,
        'extract_flat': 'in_playlist',  
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(CHANNEL_PLAYLISTS_URL, download=False)

    # yt-dlp returns playlists in info['entries'] when pointing at /playlists tab
    raw_entries = info.get("entries", []) if info else []

    playlists = []
    for entry in raw_entries:
        if not entry:
            continue
        # entry typically contains 'id' and 'title' for playlists
        pid = entry.get("id")
        ptitle = entry.get("title","Unknown Playlist")
        if not pid:
            # sometimes the url is present instead
            url = entry.get("url") or entry.get("webpage_url") or ""
            match = re.search(r"list=([^&]+)", url)
            if match:
                pid = match.group(1)
            else:
                continue  
        playlists.append({"id": pid, "title": ptitle})
    
    return playlists
# ----------------------------
# Step 2: Get video IDs from a playlist from the channel
# ----------------------------
def get_videos_from_playlist(playlist_id: str):
    ydl_opts = {
        'quiet': True,
        'ignoreerrors': True,
        'extract_flat': 'in_playlist',  # only metadata, no download
    }
    
    purl = f"https://www.youtube.com/playlist?list={playlist_id}"
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(purl, download=False)

    videos = []
    for entry in info.get("entries", []):
        vid = entry.get("id")
        if not vid:
            continue  # skip broken entries

        videos.append({
            "video_id": vid,
            "title": entry.get("title", "Unknown Title")
        })

    return videos
# ----------------------------
# Step 3: Download transcripts
# ----------------------------
class BlockedByYouTube(Exception):
    """Custom signal to stop the pipeline immediately."""
    pass

def download_transcript(video_id):
    try:
        ytt_api = YouTubeTranscriptApi()
        snippets = ytt_api.fetch(video_id, languages=["en"])
        # normalize: convert objects → dicts
        transcript = [
            {
                "text": s.text,
                "start": s.start,
                "duration": s.duration,
            }
            for s in snippets
        ]
        return transcript
    except RequestBlocked:
        print(f"🛑 Blocked while fetching {video_id}. Stopping pipeline.")
        raise BlockedByYouTube()
    except (TranscriptsDisabled, NoTranscriptFound):
        print(f"No transcript found for {video_id}")
        return None
    except Exception as e:
        # Some versions of the library raise generic errors with RequestBlocked inside
        if "RequestBlocked" in str(e):
            print(f"🛑 Blocked while fetching {video_id}. Stopping pipeline.")
            raise BlockedByYouTube()
        else:
            print(f"Error downloading transcript for {video_id}: {e}")
            return None
  
# ----------------------------
# Save raw transcripts
# ----------------------------
def save_transcript_raw(video_id: str, transcript: list):
    rf_path = RAW_DIR / f"{video_id}.json"
    with open(rf_path, "w", encoding="utf-8") as f:
        json.dump(transcript, f, ensure_ascii=False, indent=2)
    print(f"Saved raw transcript → {rf_path}")

# ----------------------------
# Save the transcript text only for embedding
# ----------------------------
def save_transcript_text(video_id: str, transcript: list):
    text = " ".join([s["text"] for s in transcript])
    tf_path = TEXT_DIR / f"{video_id}.txt"
    with open(tf_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved text transcript → {tf_path}")

# -----------------------------------------
# Caching helpers
# -----------------------------------------
def load_video_cache():
    if VIDEO_CACHE_FILE.exists():
        with open(VIDEO_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_video_cache(cache):
    with open(VIDEO_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)

# -----------------------------------------
# Step 4: Full Pipeline
# -----------------------------------------
def run_full_pipeline():
    print("🔍 Getting playlists...")
    playlists = get_playlists(CHANNEL_PLAYLISTS_URL)
    print(f"Found {len(playlists)} playlists.")

    video_cache = load_video_cache()
    video_without_transcript = []

    for plist in playlists:
        pid = plist["id"]
        title = plist["title"]
        print(f"\n📁 Playlist: {title} ({pid})")

        # Check cache
        if pid in video_cache:
            print("  ✓ Loaded video IDs from cache")
            videos = video_cache[pid]
        else:
            print("  → Fetching video IDs from YouTube...")
            videos = get_videos_from_playlist(pid)
            video_cache[pid] = videos
            save_video_cache(video_cache)
            print(f"  ✓ Saved {len(videos)} videos to cache")

        try:
            # Download transcripts
            for v in videos:
                vid = v["video_id"]
                raw_path = RAW_DIR / f"{vid}.json"
                txt_path = TEXT_DIR / f"{vid}.txt"

                # skip if already processed
                if raw_path.exists() and txt_path.exists():
                    print(f"  • {vid} already downloaded — skipping")
                    continue

                print(f"  → Downloading transcript for {vid}...")
                transcript = download_transcript(vid)

                if transcript is None:
                    print(f"    ⚠️ No transcript — skipping:{vid}")
                    if vid not in video_without_transcript:
                        video_without_transcript.append(vid)
                    continue
                
                save_transcript_raw(vid, transcript)
                save_transcript_text(vid, transcript)
                # sleep a few seconds between videos to be polite to YouTube
                print("Sleeping random seconds to be polite to YT")
                #time.sleep(random.uniform(20, 40))  
        except BlockedByYouTube:
            print("\n🛑 YouTube has blocked API access.")
            print("   Pipeline stopped early to avoid further rate-limiting.\n")
            return  
        
        # sleeping for 5 to 10 mins, to be polite to YouTube
        print("Sleeping random mins to be polite to YT")
        #time.sleep(random.uniform(300, 600)) 
    
    #save videos with no transcripts
    with open(VIDEOS_WITH_NO_TRANSCRIPT_FILE, "w", encoding="utf-8") as f:
        json.dump(video_without_transcript, f, ensure_ascii=False, indent=2)
    print("\nSaved list of videos with no transcript.")
    print("\n🎉 Pipeline complete.")

if __name__ == "__main__":
    run_full_pipeline()