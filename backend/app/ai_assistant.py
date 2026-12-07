import json
import os
from typing import Any, Dict, List

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def is_ai_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") and genai is not None)


def _client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or genai is None:
        raise RuntimeError("GEMINI_API_KEY is not configured in .env")
    return genai.Client(api_key=api_key)


def ai_read_pattern_photo(image_bytes: bytes, mime_type: str, available_materials: List[str]) -> Dict[str, Any]:
    """Use Gemini Vision to read handwritten Arabic/English labels on a cardboard pattern photo."""
    client = _client()
    prompt = f"""You are a textile cutting-room assistant inspecting a photo of a white cardboard memory-foam cover pattern.
Read any handwritten Arabic or English text, arrows (e.g. اتجاه الليكرا), product codes (like HT204, HT202), fabric names (like قطيفة, هايدي, قماش محبب), and frequency notes (like تكرر or x2).
Available fabric materials in the system: {available_materials}

Return ONLY valid JSON with these exact keys:
{{
  "product": "product code like HT204 or CUSTOM",
  "name": "short descriptive part name including Arabic label if present",
  "fabric": "closest matching fabric from the available list, or new name if different",
  "orientation": "vertical" or "horizontal" (based on the stretch arrow / piece shape),
  "allow180": true or false (false if velvet / قطيفة / directional nap, otherwise true),
  "qtyPerUnit": 1 or 2,
  "widthCm": null or number if written on the pattern,
  "heightCm": null or number if written on the pattern,
  "notes": "brief 1-sentence summary of what you read on the pattern"
}}"""

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type or "image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def ai_advise_waste(nesting_summary: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze current nesting layout and suggest concrete ways to cut fabric waste and cost."""
    client = _client()
    prompt = f"""You are an industrial textile cutting-room engineer optimizing memory foam cover markers.
Analyze this live nesting result and give 3 to 4 crisp, practical, numbers-driven recommendations (in English, keeping Arabic fabric names where helpful) to reduce waste % and EGP cost:
{json.dumps(nesting_summary, ensure_ascii=False)}

Return ONLY valid JSON:
{{
  "headline": "1-sentence diagnosis of current efficiency",
  "tips": [
    "concrete tip 1 with exact parameter to adjust (e.g., roll width, sets/lay, or fabric grouping)",
    "concrete tip 2",
    "concrete tip 3"
  ]
}}"""

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def ai_parse_order(command_text: str, available_products: List[str]) -> Dict[str, Any]:
    """Parse a natural-language Arabic or English production order into structured per-product order items."""
    client = _client()
    prompt = f"""Convert this cutting-room order instruction (Arabic or English) into structured JSON.
Available product codes in library: {available_products}
Instruction: "{command_text}"

Return ONLY valid JSON:
{{
  "orderItems": [
    {{
      "product": "matching product code from available list",
      "targetUnits": 60,
      "setsPerLayer": 3,
      "layerMode": "auto",
      "manualLayers": 20
    }}
  ],
  "summary": "short confirmation message"
}}"""

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)
