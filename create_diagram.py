"""Script to generate architecture_diagram.png using Pillow."""

from PIL import Image, ImageDraw, ImageFont
import os

def generate_diagram(output_path: str = "architecture_diagram.png"):
    width, height = 1000, 700
    img = Image.new("RGB", (width, height), color=(248, 249, 250))
    draw = ImageDraw.Draw(img)

    # Colors
    primary = (30, 41, 59)      # Dark Slate
    accent = (37, 99, 235)      # Blue
    node_bg = (255, 255, 255)   # White
    border_col = (203, 213, 225)# Gray border
    text_col = (15, 23, 42)     # Charcoal

    try:
        font_title = ImageFont.truetype("arial.ttf", 24)
        font_box = ImageFont.truetype("arial.ttf", 16)
        font_sub = ImageFont.truetype("arial.ttf", 12)
    except:
        font_title = font_box = font_sub = ImageFont.load_default()

    # Title
    draw.text((40, 30), "OrbitDesk Local Support Agent Network - LangGraph Architecture", fill=primary, font=font_title)

    # Draw Nodes
    nodes = [
        ("1. TRIAGE NODE", "Classifies query (Answerable, Clarification, Escalation, Out-of-scope)", (400, 100, 600, 170)),
        ("2. RETRIEVAL NODE", "Local vector search (sentence-transformers / KB + cases)", (120, 260, 380, 330)),
        ("3. GENERATION NODE", "Local LLM answer generation (Qwen2.5-1.5B)", (120, 400, 380, 470)),
        ("4. VERIFICATION NODE", "Groundedness check, source citations, schema validation", (400, 540, 600, 610)),
        ("DIRECT RESPONSE PATH", "Formated refusal / clarification / escalation schema", (620, 330, 880, 400)),
    ]

    for title, desc, box in nodes:
        draw.rectangle(box, fill=node_bg, outline=accent, width=2)
        draw.text((box[0] + 15, box[1] + 12), title, fill=primary, font=font_box)
        draw.text((box[0] + 15, box[1] + 38), desc[:45], fill=text_col, font=font_sub)
        if len(desc) > 45:
            draw.text((box[0] + 15, box[1] + 52), desc[45:], fill=text_col, font=font_sub)

    # Draw Arrows
    arrows = [
        ((500, 170), (250, 260), "Answerable"),
        ((500, 170), (750, 330), "Non-Answerable"),
        ((250, 330), (250, 400), "Passages"),
        ((250, 470), (500, 540), "Draft Answer"),
        ((750, 400), (500, 540), "Formatted Schema"),
        ((400, 575), (250, 435), "Retry Path (retry_count < 1)"),
    ]

    for start, end, label in arrows:
        draw.line([start, end], fill=accent, width=2)
        mid_x = (start[0] + end[0]) // 2
        mid_y = (start[1] + end[1]) // 2
        draw.text((mid_x + 5, mid_y - 10), label, fill=(100, 116, 139), font=font_sub)

    img.save(output_path)
    print(f"Diagram saved to {output_path}")

if __name__ == "__main__":
    generate_diagram()
