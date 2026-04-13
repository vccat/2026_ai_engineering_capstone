import re
from pathlib import Path
from statistics import mean

from punctfix import PunctFixer
from project_path import get_project_root

# ----------------------------
# Paths
# ----------------------------
ROOT = get_project_root()
TEXT_DIR = ROOT / "data" / "text_for_embedding"

# ----------------------------
# 1) Normalization
# ----------------------------
def normalize_transcript_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ----------------------------
# 2) Quality check
# ----------------------------
def analyze_transcript_quality(text: str):
    text = text.strip()
    total_chars = len(text)
    if total_chars == 0:
        return {"quality": "very_bad"}

    puncts = re.findall(r"[.,?!]", text)
    punct_per_kchars = len(puncts) / (total_chars / 1000 + 1e-9)

    sentences = re.split(r"[.?!]", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    avg_sentence_len = mean(len(s) for s in sentences) if sentences else total_chars

    unbroken_segments = re.split(r"[.,?!]", text)
    longest_unbroken = max(len(s) for s in unbroken_segments) if unbroken_segments else total_chars

    if punct_per_kchars < 3 and avg_sentence_len > 300 and longest_unbroken > 800:
        quality = "very_bad"
    elif punct_per_kchars >= 8 and avg_sentence_len <= 180 and longest_unbroken <= 400:
        quality = "good"
    else:
        quality = "bad"

    return {"quality": quality}

# ----------------------------
# 3) Load punctuator once
# ----------------------------
_FIXER = PunctFixer(language="en")

# ----------------------------
# Main processing
# ----------------------------
def process_all_files_in_place(text_dir: Path):
    for path in sorted(text_dir.glob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="ignore")

        # Normalize first
        normalized = normalize_transcript_text(raw)

        # Check quality
        quality = analyze_transcript_quality(normalized)["quality"]

        # Punctuate only if needed
        if quality in ("bad", "very_bad"):
            processed = _FIXER.punctuate(normalized)
            action = "punctuated"
        else:
            processed = normalized
            action = "normalized only"

        # Write back
        path.write_text(processed, encoding="utf-8")

        print(f"{path.name}: {action} ({quality})")

if __name__ == "__main__":
    process_all_files_in_place(TEXT_DIR)
