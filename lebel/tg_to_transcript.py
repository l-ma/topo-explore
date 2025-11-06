import textgrid
import os

def extract_text_from_textgrid(textgrid_path):
    """Extract full text transcript from a TextGrid file."""
    tg = textgrid.TextGrid.fromFile(textgrid_path)
    
    # Find the word tier
    word_tier = None
    for tier in tg.tiers:
        if tier.name == "word":
            word_tier = tier
            break
    
    if word_tier is None:
        return None
    
    # Markers to keep as sentence breaks
    keep_markers = {} # "{LG}", "{CG}", "{LS}", "{NS}"
    
    # Extract all words, keeping only the specified markers
    words = []
    for interval in word_tier:
        text = interval.mark.strip()
        if not text or text == "":
            continue
        
        # Keep the three specified markers
        if text in keep_markers:
            words.append(text)
        # Skip "sp" and other markers (anything in braces that's not in keep_markers)
        elif text == "sp":
            continue
        elif text.startswith("{") and text.endswith("}"):
            continue  # Skip other markers like {NS}, {BR}, {IG}, etc.
        else:
            # It's a regular word
            words.append(text)
        # words.append(text)
    
    # Join words with spaces and convert to lowercase for readability
    # Keep markers uppercase so they stand out
    full_text_parts = []
    for word in words:
        if word in keep_markers:
            full_text_parts.append(word)
        if word.startswith("{") and word.endswith("}"):
            full_text_parts.append(word)
        else:
            full_text_parts.append(word.lower())
    
    full_text = " ".join(full_text_parts)
    return full_text

# Example usage:

# "exorcism", "legacy", "haveyoumethimyet", 
stories = ["buck", "naked", "sloth", "fromboyhoodtofatherhood", "tildeath", "swimmingwithastronauts", "howtodraw", "stagefright", "avatar", "itsabox", "adollshouse", "myfirstdaywiththeyankees", "odetostepfather", "eyespy", "adventuresinsayingyes", "thatthingonmyarm", "inamoment", "theclosetthatateeverything", "souls", "wheretheressmoke", "hangtime", "life", "alternateithicatom", "undertheinfluence"]
for story in stories:
    print(f"Processing {story}")
    textgrid_path = f"/mnt/upschrimpf2/scratch/lmarinov/ds003020/derivative/TextGrids/{story}.TextGrid"
    text = extract_text_from_textgrid(textgrid_path)
    os.makedirs(f"/mnt/upschrimpf2/scratch/lmarinov/topo-explore/lebel/transcripts", exist_ok=True)
    with open(f"/mnt/upschrimpf2/scratch/lmarinov/topo-explore/lebel/transcripts/{story}.txt", "w") as f:
        f.write(text)