import argparse
import json
import re
from pathlib import Path
from typing import Any, TypedDict

from env_utils import get_gemini_api_key
from media_naming import slugify


DEFAULT_OUT = Path("visual-pipeline/scenes")
DEFAULT_MODEL = "gemini-2.5-flash"
LONG_FORM_MAX_SCENES = 80
GEMINI_PROMPT_BATCH_SIZE = 5
CHARACTER_CONTINUITY_PREFIX = "Character continuity:"
ENVIRONMENT_CONTINUITY_PREFIX = "Visual continuity:"
SCENE_PROMPT_MARKER = "Scene prompt:"
NAME_STOPWORDS = {
    "A",
    "An",
    "Are",
    "At",
    "American",
    "But",
    "Character",
    "Cinematic",
    "Do",
    "Enough",
    "For",
    "Friends",
    "From",
    "Hey",
    "He",
    "I",
    "In",
    "It",
    "Keep",
    "Look",
    "Mood",
    "Muted",
    "No",
    "Of",
    "One",
    "Other",
    "Scene",
    "Really",
    "Run",
    "She",
    "Soft",
    "Sometimes",
    "Suddenly",
    "The",
    "Then",
    "They",
    "This",
    "Use",
    "Vertical",
    "Where",
    "You",
}
VISUAL_REFERENCE_KEYWORDS = {
    "backpack",
    "beard",
    "bow",
    "cat",
    "coat",
    "dress",
    "eyes",
    "fur",
    "glasses",
    "hair",
    "hat",
    "jacket",
    "shirt",
    "shoes",
    "sweater",
    "wearing",
}
ENVIRONMENT_TERMS = [
    "school gate",
    "school yard",
    "school classroom",
    "cafeteria table",
    "data center",
    "ai factory",
    "factory floor",
    "conference room",
    "city street",
    "control room",
    "living room",
    "classroom",
    "cafeteria",
    "school",
    "bakery",
    "street",
    "office",
    "diner",
    "stage",
    "lab",
    "laboratory",
    "factory",
    "campus",
    "yard",
    "gate",
    "room",
    "table",
]
STYLE_TERMS = [
    "3d animated",
    "cinematic",
    "documentary",
    "realistic",
    "heartwarming",
    "warm pastel",
    "soft golden sunlight",
    "smooth 3d render",
    "premium editorial",
    "dramatic lighting",
    "soft lighting",
]


class PipelineState(TypedDict, total=False):
    transcript: str
    story_title: str
    model: str
    visual_style: str
    target_seconds: int
    max_scenes: int
    frame_aspect_ratio: str
    chunks: list[dict[str, Any]]
    scenes: list[dict[str, Any]]
    out_dir: str
    fallback_on_error: bool
    character_reference: str
    environment_reference: str


def sentence_split(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def split_long_text(text: str, target_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [
        " ".join(words[index : index + target_words]).strip()
        for index in range(0, len(words), target_words)
    ]


def estimate_duration_seconds(text: str, target_seconds: int) -> int:
    word_count = max(1, len(text.split()))
    duration = round(word_count / 2.5)
    return max(5, min(14, duration or target_seconds))


def normalize_max_scenes(max_scenes: int, frame_aspect_ratio: str) -> int:
    max_scenes = max(0, int(max_scenes or 0))
    if frame_aspect_ratio == "16:9":
        if max_scenes == 0:
            return LONG_FORM_MAX_SCENES
        return min(max_scenes, LONG_FORM_MAX_SCENES)
    return max_scenes


def format_timecode(start_seconds: int, duration_seconds: int) -> tuple[str, int]:
    end_seconds = start_seconds + duration_seconds

    def fmt(value: int) -> str:
        minutes = value // 60
        seconds = value % 60
        return f"{minutes:02d}:{seconds:02d}"

    return f"{fmt(start_seconds)}-{fmt(end_seconds)}", end_seconds


def chunk_transcript_node(state: PipelineState) -> PipelineState:
    transcript = state["transcript"]
    target_seconds = int(state.get("target_seconds", 8))
    target_words = max(14, target_seconds * 3)
    frame_aspect_ratio = state.get("frame_aspect_ratio") or "16:9"
    max_scenes = normalize_max_scenes(int(state.get("max_scenes") or 0), frame_aspect_ratio)
    sentences = sentence_split(transcript)
    if len(sentences) <= 1:
        sentences = split_long_text(transcript, target_words)

    chunks: list[dict[str, Any]] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())
        if sentence_words > target_words * 2:
            if current:
                text = " ".join(current).strip()
                chunks.append({"source_index": len(chunks) + 1, "narration_cue": text})
                current = []
                current_words = 0
            for part in split_long_text(sentence, target_words):
                chunks.append({"source_index": len(chunks) + 1, "narration_cue": part})
            continue
        if current and current_words + sentence_words > target_words:
            text = " ".join(current).strip()
            chunks.append({"source_index": len(chunks) + 1, "narration_cue": text})
            current = []
            current_words = 0
        current.append(sentence)
        current_words += sentence_words

    if current:
        text = " ".join(current).strip()
        chunks.append({"source_index": len(chunks) + 1, "narration_cue": text})

    if max_scenes and len(chunks) > max_scenes:
        merged: list[dict[str, Any]] = []
        bucket_size = max(1, round(len(chunks) / max_scenes))
        for index in range(0, len(chunks), bucket_size):
            narration = " ".join(item["narration_cue"] for item in chunks[index : index + bucket_size])
            merged.append({"source_index": len(merged) + 1, "narration_cue": narration})
        chunks = merged[:max_scenes]

    return {"chunks": chunks}


def response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "scenes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source_index": {"type": "integer"},
                        "title": {"type": "string"},
                        "narration_cue": {"type": "string"},
                        "image_prompt": {"type": "string"},
                        "video_prompt": {"type": "string"},
                    },
                    "required": ["source_index", "title", "narration_cue", "image_prompt", "video_prompt"],
                },
            }
        },
        "required": ["scenes"],
    }


def clean_prompt(value: str) -> str:
    value = re.sub(r"\s+", " ", value).strip()
    value = value.replace("NVIDIA logo", "generic technology brand mark")
    return value


def clean_character_reference(value: str) -> str:
    lines = [clean_prompt(line) for line in value.splitlines()]
    return "\n".join(line for line in lines if line)


def prompt_texts_from_scenes(scenes: list[dict[str, Any]] | None) -> list[str]:
    if not scenes:
        return []
    texts: list[str] = []
    for scene in scenes:
        for key in ("image_prompt", "video_prompt", "narration_cue"):
            raw_value = str(scene.get(key, ""))
            if key in {"image_prompt", "video_prompt"}:
                value = strip_character_reference_from_prompt(raw_value)
            else:
                value = clean_prompt(raw_value)
            if value:
                texts.append(value)
    return texts


def is_likely_character_name(name: str, text: str) -> bool:
    escaped = re.escape(name)
    return any(
        re.search(pattern, text)
        for pattern in (
            rf"\bnamed\s+{escaped}\b",
            rf"\b{escaped}\s*,\s*(?:a|an|the)\b",
            rf"\b{escaped}(?:['\u2019]s)?\b[^.!?]{{0,140}}\b(?:with|wearing|has|had|is|was)\b",
        )
    )


def candidate_character_names(text: str) -> list[str]:
    named_matches = re.findall(r"\bnamed\s+([A-Z][A-Za-z]{1,}(?:\s+[A-Z][A-Za-z]{1,})?)", text)
    counts: dict[str, int] = {}
    for match in re.findall(r"\b[A-Z][A-Za-z]{1,}(?:\s+[A-Z][A-Za-z]{1,})?\b", text):
        name = match.strip()
        first_word = name.split()[0]
        if first_word in NAME_STOPWORDS or name in NAME_STOPWORDS:
            continue
        counts[name] = counts.get(name, 0) + 1

    names: list[str] = []
    for name in named_matches:
        if name not in names:
            names.append(name)
    for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        if count >= 2 and name not in names and is_likely_character_name(name, text):
            names.append(name)
    return names[:8]


def strip_dialogue(value: str) -> str:
    value = re.sub(r'"[^"]*"', "", value)
    value = re.sub(r"'[^']*'", "", value)
    value = re.sub(r"[\u201c\u201d][^\u201c\u201d]*[\u201c\u201d]", "", value)
    return value


def reference_sentence_score(name: str, sentence: str) -> int:
    lower = sentence.lower()
    score = visual_reference_score(sentence) * 3
    if re.search(rf"\bnamed\s+{re.escape(name)}\b", sentence):
        score += 4
    if re.search(rf"\b{re.escape(name)}\s*,\s*(?:a|an|the)\b", sentence):
        score += 4
    if re.search(rf"\b{re.escape(name)}(?:['\u2019]s)?\b", sentence):
        score += 2
    if "wearing" in lower or " with " in lower:
        score += 2
    return score


def visual_reference_score(sentence: str) -> int:
    lower = sentence.lower()
    tokens = set(re.findall(r"[a-z0-9]+", lower))
    return sum(
        1
        for keyword in VISUAL_REFERENCE_KEYWORDS
        if all(part in tokens for part in re.findall(r"[a-z0-9]+", keyword.lower()))
    )


def compact_reference_text(value: str, max_chars: int = 230) -> str:
    value = clean_prompt(strip_dialogue(value))
    value = re.sub(r"^A [^.]{0,120}\. ", "", value)
    value = re.split(r"\b(?:No readable text|Vertical|Cinematic depth|Soft lighting)\b", value, maxsplit=1)[0]
    value = re.split(
        r"\b(?:appeared|appears|asked|holds|looks|noticed|notices|offers|runs|sits|stands|walks|watches)\b",
        value,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    value = re.sub(r"^(?:At lunch,\s*)?(?:Then|Suddenly|In the background,)\s+", "", value, flags=re.IGNORECASE)
    value = value.strip(" .,;:")
    if len(value) <= max_chars:
        return value
    return value[:max_chars].rsplit(" ", 1)[0].strip(" .,;:") + "."


def best_character_context(name: str, sentences: list[str]) -> str:
    matching: list[str] = []
    for index, sentence in enumerate(sentences):
        if not re.search(rf"\b{re.escape(name)}(?:['\u2019]s)?\b", sentence):
            continue
        candidates = [sentence]
        if index + 1 < len(sentences) and visual_reference_score(sentences[index + 1]) > 0:
            candidates.append(f"{sentence} {sentences[index + 1]}")
        matching.extend(candidates)
    if not matching:
        return ""
    matching.sort(key=lambda sentence: reference_sentence_score(name, sentence), reverse=True)
    if visual_reference_score(matching[0]) <= 0:
        return ""
    return compact_reference_text(matching[0])


def unnamed_character_reference_lines(text: str) -> list[str]:
    lower = text.lower()
    lines: list[str] = []

    muscular_match = re.search(
        r"\b(?:a|the)\s+([^.!?]{0,80}muscular[^.!?]{0,120})",
        text,
        flags=re.IGNORECASE,
    )
    if muscular_match:
        description = compact_reference_text(muscular_match.group(0), max_chars=170)
        lines.append(f"- Protective big cat: {description}.")

    if "bully" in lower and ("cat" in lower or "cats" in lower):
        lines.append(
            "- Bully cats: same mischievous school cat student group; consistent colors, uniforms, and proportions."
        )

    return lines


def build_character_reference(transcript: str, generated_scenes: list[dict[str, Any]] | None = None) -> str:
    transcript_text = clean_prompt(transcript)
    if not transcript_text:
        return ""

    sentences = sentence_split(transcript_text)

    lines: list[str] = []
    for name in candidate_character_names(transcript_text):
        context = best_character_context(name, sentences)
        if context:
            lines.append(f"- {name}: {context}.")

    for line in unnamed_character_reference_lines(transcript):
        if line not in lines:
            lines.append(line)

    return "\n".join(lines[:10])


def ordered_environment_terms(text: str) -> list[str]:
    lower = text.lower()
    found: list[tuple[int, str]] = []
    for term in ENVIRONMENT_TERMS:
        position = lower.find(term)
        if position >= 0:
            found.append((position, term))

    selected: list[tuple[int, str]] = []
    for position, term in sorted(found, key=lambda item: (-len(item[1]), item[0])):
        if any(term in selected_term or selected_term in term for _, selected_term in selected):
            continue
        selected.append((position, term))
    return [term for _, term in sorted(selected, key=lambda item: item[0])]


def infer_visual_style_from_texts(texts: list[str]) -> str:
    combined = " ".join(clean_prompt(text) for text in texts if text)
    lower = combined.lower()
    parts: list[str] = []

    style_sentence_match = re.search(
        r"\bA\s+([^.!?]{0,120}(?:animated|cinematic|documentary|realistic|render|illustration)[^.!?]{0,80})[.!?]",
        combined,
        flags=re.IGNORECASE,
    )
    if style_sentence_match:
        parts.append(style_sentence_match.group(1).strip(" .,;:"))

    for term in STYLE_TERMS:
        if term in lower and term not in " ".join(parts).lower():
            parts.append(term)

    value = ", ".join(parts[:5])
    return compact_reference_text(value, max_chars=180) if value else ""


def build_environment_reference(
    transcript: str,
    visual_style: str,
    story_title: str,
    generated_scenes: list[dict[str, Any]] | None = None,
    manual_reference: str = "",
) -> str:
    manual_reference = clean_character_reference(manual_reference)
    if manual_reference:
        return manual_reference

    scene_texts = prompt_texts_from_scenes(generated_scenes)
    sources = [clean_prompt(transcript), *scene_texts]
    combined = " ".join(source for source in sources if source)
    lines: list[str] = []

    master_style = clean_prompt(visual_style) or infer_visual_style_from_texts(scene_texts)
    if master_style:
        lines.append(f"- Master visual prompt: {compact_reference_text(master_style, max_chars=180)}.")

    location_terms = ordered_environment_terms(combined)
    if location_terms:
        unique_terms = list(dict.fromkeys(location_terms))[:12]
        locations = ", ".join(unique_terms)
        lines.append(
            f"- Story environments: {locations}; keep layout, props, lighting, color palette, weather, era, and production design consistent when revisited."
        )
    elif story_title:
        lines.append(
            f"- Story world: {clean_prompt(story_title)}; keep settings, props, lighting, color palette, weather, era, and production design consistent."
        )

    return "\n".join(lines[:3])


def reference_line_matches_scene(line: str, scene_text: str) -> bool:
    haystack = scene_text.lower()
    clean_line = line.lstrip("- ").strip()
    label = clean_line.split(":", 1)[0].strip().lower()
    if label and re.search(rf"\b{re.escape(label)}\b", haystack):
        return True

    if "bully" in label:
        return "bully" in haystack or "bullies" in haystack
    if "protective" in label or "muscular" in clean_line.lower():
        return any(token in haystack for token in ("muscular", "black jacket", "big cat", "big brother cat", "large cat"))

    label_tokens = [token for token in re.findall(r"[a-z0-9]+", label) if len(token) > 3]
    return bool(label_tokens and all(token in haystack for token in label_tokens))


def select_character_reference(character_reference: str, scene_text: str) -> str:
    lines = [line.strip() for line in character_reference.splitlines() if line.strip()]
    if not lines:
        return clean_prompt(character_reference)
    selected = [line for line in lines if reference_line_matches_scene(line, scene_text)]
    if not selected:
        selected = lines[:3]
    return " ".join(selected)


def select_environment_reference(environment_reference: str) -> str:
    lines = [line.strip() for line in environment_reference.splitlines() if line.strip()]
    return " ".join(lines[:3])


def strip_character_reference_from_prompt(prompt: str) -> str:
    prompt = clean_prompt(prompt)
    lower = prompt.lower()
    has_known_prefix = lower.startswith(CHARACTER_CONTINUITY_PREFIX.lower()) or lower.startswith(
        ENVIRONMENT_CONTINUITY_PREFIX.lower()
    )
    if has_known_prefix and SCENE_PROMPT_MARKER in prompt:
        return prompt.split(SCENE_PROMPT_MARKER, 1)[1].strip()
    return prompt


def add_character_reference_to_prompt(
    prompt: str,
    character_reference: str,
    scene_text: str,
    environment_reference: str = "",
) -> str:
    prompt = strip_character_reference_from_prompt(prompt)
    character_reference = clean_character_reference(character_reference)
    environment_reference = clean_character_reference(environment_reference)
    if not prompt:
        return prompt

    continuity_parts: list[str] = []
    if character_reference:
        selected_reference = select_character_reference(character_reference, f"{scene_text} {prompt}")
        continuity_parts.append(
            f"{CHARACTER_CONTINUITY_PREFIX} keep exact same character designs only for characters already present in this scene; do not add unrelated props or actions. {selected_reference}"
        )
    if environment_reference:
        selected_environment = select_environment_reference(environment_reference)
        continuity_parts.append(
            f"{ENVIRONMENT_CONTINUITY_PREFIX} preserve style, layout, props, lighting, palette, weather, and era only as support for this scene; never override the scene action. {selected_environment}"
        )
    if not continuity_parts:
        return prompt

    return f"{SCENE_PROMPT_MARKER} {prompt} Continuity constraints: {' '.join(continuity_parts)}"


def local_prompt_fallback(
    chunks: list[dict[str, Any]],
    visual_style: str,
    frame_aspect_ratio: str,
    character_reference: str,
    environment_reference: str,
) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    for item in chunks:
        narration = item["narration_cue"].strip()
        narration_without_terminal = narration.rstrip(".!?")
        title_words = re.sub(r"[^A-Za-z0-9 ]", " ", narration_without_terminal).split()
        title = " ".join(title_words[:6]) or f"Scene {item['source_index']}"
        image_prompt = (
            f"Cinematic documentary still representing this narration: {narration_without_terminal}. "
            f"{visual_style}, expressive composition, clear central subject, dramatic but realistic lighting, "
            f"premium editorial image, no readable text, no logos, no watermark, {frame_aspect_ratio}."
        )
        video_prompt = (
            f"Short cinematic documentary video representing this narration: {narration_without_terminal}. "
            f"{frame_aspect_ratio} frame, slow controlled camera movement, subtle subject motion, realistic atmosphere, "
            "no readable text, no logos."
        )
        scenes.append(
            {
                "source_index": item["source_index"],
                "title": title,
                "narration_cue": narration,
                "image_prompt": add_character_reference_to_prompt(
                    image_prompt,
                    character_reference,
                    narration,
                    environment_reference,
                ),
                "video_prompt": add_character_reference_to_prompt(
                    video_prompt,
                    character_reference,
                    narration,
                    environment_reference,
                ),
            }
        )
    return scenes


def parse_gemini_json_response(response: Any) -> dict[str, Any]:
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        return parsed

    text = (getattr(response, "text", "") or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        if start >= 0:
            try:
                parsed_partial, _ = json.JSONDecoder().raw_decode(text[start:])
                return parsed_partial
            except json.JSONDecodeError:
                pass
        preview = clean_prompt(text[:240])
        raise ValueError(
            "Gemini returned invalid or truncated JSON. "
            f"Response length={len(text)} chars. Preview: {preview}"
        )


def call_gemini_for_batch(
    client: Any,
    types: Any,
    *,
    model: str,
    story_title: str,
    visual_style: str,
    frame_aspect_ratio: str,
    character_reference: str,
    environment_reference: str,
    batch: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    chunk_text = "\n".join(
        f"{item['source_index']}. {item['narration_cue']}" for item in batch
    )
    prompt = f"""
You are a senior documentary producer and AI visual prompt writer.

Story title: {story_title}
Visual style: {visual_style}
Frame aspect ratio: {frame_aspect_ratio}
Character reference for continuity:
{character_reference or "Infer recurring character designs from the narration and keep them consistent."}
Environment and master visual reference for continuity:
{environment_reference or visual_style}

Convert each numbered narration segment into one production scene.
Return JSON only. Keep source_index identical to the input number.

Rules:
- One output scene per input narration segment.
- title: 2-6 words, specific and editorial.
- narration_cue: copy the input narration segment exactly.
- image_prompt: one concise cinematic {frame_aspect_ratio} still-image prompt, 55-95 words. Mention composition, visible subject, mood, lighting, realism/style, and "no readable text, no logos, no watermark".
- video_prompt: one concise short {frame_aspect_ratio} motion prompt, 55-95 words. Mention camera motion, subject movement, mood, and "no readable text, no logos". Do not hard-code a duration.
- Include short stable descriptors for each recurring character visible in that scene. The pipeline will add the full character continuity block later, so do not paste the entire character reference into the output prompts.
- If a character is absent from a scene, do not add that character just because they appear in the reference.
- Preserve the master visual style and story-world continuity with concise wording. The pipeline will add the full visual continuity block later, so do not paste the entire environment reference into the output prompts.
- Use only environments and props supported by the narration segment and the environment reference. Do not jump to unrelated backgrounds.
- Avoid exact likenesses of real people unless the transcript explicitly requires licensed footage.
- Do not add facts that are not in the narration.

Narration segments:
{chunk_text}
""".strip()

    response = client.models.generate_content(
        model=model,
        contents=[prompt],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=response_schema(),
        ),
    )
    parsed = parse_gemini_json_response(response)
    return parsed["scenes"]


def generate_batch_with_recovery(
    client: Any,
    types: Any,
    *,
    model: str,
    story_title: str,
    visual_style: str,
    frame_aspect_ratio: str,
    character_reference: str,
    environment_reference: str,
    batch: list[dict[str, Any]],
    fallback_on_error: bool,
) -> list[dict[str, Any]]:
    try:
        return call_gemini_for_batch(
            client,
            types,
            model=model,
            story_title=story_title,
            visual_style=visual_style,
            frame_aspect_ratio=frame_aspect_ratio,
            character_reference=character_reference,
            environment_reference=environment_reference,
            batch=batch,
        )
    except Exception as exc:
        if len(batch) > 1:
            recovered: list[dict[str, Any]] = []
            for item in batch:
                recovered.extend(
                    generate_batch_with_recovery(
                        client,
                        types,
                        model=model,
                        story_title=story_title,
                        visual_style=visual_style,
                        frame_aspect_ratio=frame_aspect_ratio,
                        character_reference=character_reference,
                        environment_reference=environment_reference,
                        batch=[item],
                        fallback_on_error=fallback_on_error,
                    )
                )
            return recovered

        if fallback_on_error:
            return local_prompt_fallback(
                batch,
                visual_style,
                frame_aspect_ratio,
                character_reference,
                environment_reference,
            )

        raise RuntimeError(
            "Gemini prompt JSON could not be parsed even for a single scene. "
            "Enable 'Use local draft prompts if Gemini quota fails' or retry with shorter input/master notes."
        ) from exc


def number_scenes_for_output(state: PipelineState, scenes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str]:
    scenes = sorted(scenes, key=lambda item: int(item.get("source_index", 0)))
    target_seconds = int(state.get("target_seconds", 8))
    frame_aspect_ratio = state.get("frame_aspect_ratio") or "16:9"
    character_reference = clean_character_reference(state.get("character_reference", "")) or build_character_reference(
        state.get("transcript", ""),
        scenes,
    )
    environment_reference = build_environment_reference(
        state.get("transcript", ""),
        state.get("visual_style", ""),
        state.get("story_title", ""),
        scenes,
        state.get("environment_reference", ""),
    )
    numbered: list[dict[str, Any]] = []
    cursor = 0

    for index, scene in enumerate(scenes, start=1):
        narration = clean_prompt(scene.get("narration_cue", ""))
        duration = estimate_duration_seconds(narration, target_seconds)
        timecode, cursor = format_timecode(cursor, duration)
        title = clean_prompt(scene.get("title") or f"Scene {index}")
        scene_text = f"{title} {narration}"
        image_prompt = add_character_reference_to_prompt(
            clean_prompt(scene.get("image_prompt", "")),
            character_reference,
            scene_text,
            environment_reference,
        )
        video_prompt = add_character_reference_to_prompt(
            clean_prompt(scene.get("video_prompt", "")),
            character_reference,
            scene_text,
            environment_reference,
        )
        numbered.append(
            {
                "scene_number": index,
                "scene_id": f"scene_{index:02d}_{slugify(title, max_length=50)}",
                "title": title,
                "timecode": timecode,
                "frame_aspect_ratio": frame_aspect_ratio,
                "narration_cue": narration,
                "image_prompt": image_prompt,
                "video_prompt": video_prompt,
            }
        )

    return numbered, character_reference, environment_reference


def write_scene_outputs(scenes: list[dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_dir = out_dir / "image-prompts"
    video_dir = out_dir / "video-prompts"
    image_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "nvidia-scenes.json"
    csv_path = out_dir / "nvidia-scenes.csv"
    json_path.write_text(json.dumps(scenes, indent=2, ensure_ascii=False), encoding="utf-8")

    import csv

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scene_number",
                "scene_id",
                "title",
                "timecode",
                "frame_aspect_ratio",
                "narration_cue",
                "image_prompt",
                "video_prompt",
            ],
        )
        writer.writeheader()
        writer.writerows(scenes)

    for scene in scenes:
        (image_dir / f"{scene['scene_id']}.txt").write_text(scene["image_prompt"] + "\n", encoding="utf-8")
        (video_dir / f"{scene['scene_id']}.txt").write_text(scene["video_prompt"] + "\n", encoding="utf-8")


def write_partial_outputs(state: PipelineState, generated: list[dict[str, Any]]) -> None:
    out_dir = Path(state.get("out_dir") or str(DEFAULT_OUT))
    numbered, _, _ = number_scenes_for_output({**state, "scenes": generated}, generated)
    write_scene_outputs(numbered, out_dir)


def generate_prompts_node(state: PipelineState) -> PipelineState:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit("Missing google-genai. Run: python -m pip install -r visual-pipeline/requirements.txt") from exc

    client = genai.Client(api_key=get_gemini_api_key())
    model = state.get("model") or DEFAULT_MODEL
    story_title = state.get("story_title") or "Untitled Story"
    visual_style = state.get("visual_style") or (
        "premium cinematic business documentary, realistic, dark neutral palette with controlled accent light"
    )
    frame_aspect_ratio = state.get("frame_aspect_ratio") or "16:9"
    character_reference = clean_character_reference(state.get("character_reference", "")) or build_character_reference(
        state.get("transcript", "")
    )
    environment_reference = build_environment_reference(
        state.get("transcript", ""),
        visual_style,
        story_title,
        manual_reference=state.get("environment_reference", ""),
    )

    generated: list[dict[str, Any]] = []
    chunks = state.get("chunks", [])
    batch_size = GEMINI_PROMPT_BATCH_SIZE
    for index in range(0, len(chunks), batch_size):
        batch = chunks[index : index + batch_size]
        generated.extend(
            generate_batch_with_recovery(
                client,
                types,
                model=model,
                story_title=story_title,
                visual_style=visual_style,
                frame_aspect_ratio=frame_aspect_ratio,
                character_reference=character_reference,
                environment_reference=environment_reference,
                batch=batch,
                fallback_on_error=bool(state.get("fallback_on_error", False)),
            )
        )
        write_partial_outputs(
            {
                **state,
                "character_reference": character_reference,
                "environment_reference": environment_reference,
            },
            generated,
        )
        print(f"Generated {len(generated)}/{len(chunks)} scene prompt(s).", flush=True)

    return {
        "scenes": generated,
        "character_reference": character_reference,
        "environment_reference": environment_reference,
    }


def validate_and_number_node(state: PipelineState) -> PipelineState:
    numbered, character_reference, environment_reference = number_scenes_for_output(
        state,
        state.get("scenes", []),
    )

    return {
        "scenes": numbered,
        "character_reference": character_reference,
        "environment_reference": environment_reference,
    }


def write_outputs_node(state: PipelineState) -> PipelineState:
    out_dir = Path(state.get("out_dir") or str(DEFAULT_OUT))
    scenes = state.get("scenes", [])
    write_scene_outputs(scenes, out_dir)

    return {}


def build_graph():
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise SystemExit(
            "LangGraph is not installed. Run: python -m pip install -r visual-pipeline/requirements.txt"
        ) from exc

    graph = StateGraph(PipelineState)
    graph.add_node("chunk_transcript", chunk_transcript_node)
    graph.add_node("generate_prompts", generate_prompts_node)
    graph.add_node("validate_and_number", validate_and_number_node)
    graph.add_node("write_outputs", write_outputs_node)
    graph.add_edge(START, "chunk_transcript")
    graph.add_edge("chunk_transcript", "generate_prompts")
    graph.add_edge("generate_prompts", "validate_and_number")
    graph.add_edge("validate_and_number", "write_outputs")
    graph.add_edge("write_outputs", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn a transcript into scene prompts with LangGraph + Gemini.")
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--story-title", default="Untitled Story")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--target-seconds", type=int, default=8)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--frame-aspect-ratio", default="16:9", choices=["16:9", "9:16"])
    parser.add_argument("--fallback-on-error", action="store_true")
    parser.add_argument(
        "--character-reference",
        default="",
        help="Optional character bible to include in every scene prompt for visual continuity.",
    )
    parser.add_argument(
        "--character-reference-file",
        type=Path,
        help="Optional text file containing recurring character descriptions.",
    )
    parser.add_argument(
        "--environment-reference",
        default="",
        help="Optional master environment/style bible to include in every scene prompt for story-world continuity.",
    )
    parser.add_argument(
        "--environment-reference-file",
        type=Path,
        help="Optional text file containing recurring environment, prop, palette, and lighting descriptions.",
    )
    parser.add_argument(
        "--visual-style",
        default="premium cinematic business documentary, realistic, dark neutral palette with controlled accent light",
    )
    args = parser.parse_args()

    if not args.transcript.exists():
        raise SystemExit(f"Transcript not found: {args.transcript}")

    transcript = args.transcript.read_text(encoding="utf-8").strip()
    if not transcript:
        raise SystemExit("Transcript is empty.")

    character_reference_parts = []
    if args.character_reference.strip():
        character_reference_parts.append(args.character_reference.strip())
    if args.character_reference_file:
        if not args.character_reference_file.exists():
            raise SystemExit(f"Character reference file not found: {args.character_reference_file}")
        character_reference_parts.append(args.character_reference_file.read_text(encoding="utf-8").strip())
    character_reference = "\n".join(part for part in character_reference_parts if part)

    environment_reference_parts = []
    if args.environment_reference.strip():
        environment_reference_parts.append(args.environment_reference.strip())
    if args.environment_reference_file:
        if not args.environment_reference_file.exists():
            raise SystemExit(f"Environment reference file not found: {args.environment_reference_file}")
        environment_reference_parts.append(args.environment_reference_file.read_text(encoding="utf-8").strip())
    environment_reference = "\n".join(part for part in environment_reference_parts if part)

    app = build_graph()
    result = app.invoke(
        {
            "transcript": transcript,
            "story_title": args.story_title,
            "model": args.model,
            "visual_style": args.visual_style,
            "target_seconds": args.target_seconds,
            "max_scenes": args.max_scenes,
            "frame_aspect_ratio": args.frame_aspect_ratio,
            "out_dir": str(args.out),
            "fallback_on_error": args.fallback_on_error,
            "character_reference": character_reference,
            "environment_reference": environment_reference,
        }
    )
    scenes = result.get("scenes", [])
    print(f"Generated {len(scenes)} scene prompt(s) to {args.out}")


if __name__ == "__main__":
    main()
