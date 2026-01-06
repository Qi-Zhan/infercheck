import hashlib
import re
import concurrent.futures
import json
import logging
from openai import OpenAI
from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple, Set

from config import (
    resolve_llm_api_key,
    resolve_llm_base_url,
    resolve_llm_cache_path,
    resolve_llm_model_path,
)

logger = logging.getLogger(__name__)


class LLMCache:
    def __init__(self, path: str | Path | None = None):
        self.path = resolve_llm_cache_path(path)

        self._entries: Dict[str, Any] = {}
        if self.path and self.path.exists():
            try:
                with self.path.open("r", encoding="utf-8") as handle:
                    self._entries = json.load(handle)
            except (json.JSONDecodeError, OSError):
                logger.warning(
                    "Failed to load LLM cache from %s; starting empty", self.path
                )
                self._entries = {}

    def get(self, key: str) -> Optional[Any]:
        return self._entries.get(key)

    def set(self, key: str, value: Any) -> None:
        self._entries[key] = value
        self._flush()

    def _flush(self) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("w", encoding="utf-8") as handle:
                json.dump(self._entries, handle, indent=2, sort_keys=True)
        except OSError as exc:
            logger.warning("Failed to persist LLM cache to %s: %s", self.path, exc)


class LLMService:
    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        cache_path: str | Path | None = None,
    ) -> None:
        api_key = resolve_llm_api_key(api_key)
        resolved_base = resolve_llm_base_url(api_base)
        self.client = OpenAI(api_key=api_key, base_url=resolved_base)
        self.model = resolve_llm_model_path(model)
        self.cache = LLMCache(cache_path)

    def complete_json(
        self, system_prompt: str, payload: Dict[str, Any], cache_tag: str
    ) -> Dict[str, Any]:
        payload_text = json.dumps(payload, sort_keys=True)
        cache_key = hashlib.sha256(
            (self.model + system_prompt + cache_tag + payload_text).encode("utf-8")
        ).hexdigest()
        cached = self.cache.get(cache_key) if self.cache else None
        if cached is not None:
            logger.info("LLM cache hit for tag: %s", cache_tag)
            return cached

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": payload_text},
        ]
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        parsed = extract_json_payload(content)
        if self.cache:
            self.cache.set(cache_key, parsed)
        return parsed


class LLMBucketMatcher:
    def __init__(
        self,
        service: LLMService,
        *,
        system_prompt: str,
    ) -> None:
        self.service = service
        self.system_prompt = system_prompt

    def match(
        self,
        bucket_label: str,
        left_names: List[str],
        right_names: List[str],
    ) -> List[Dict[str, Any]]:
        payload = {
            "layer": bucket_label,
            "left_names": left_names,
            "right_names": right_names,
        }
        cache_tag = f"{bucket_label}:{len(left_names)}:{len(right_names)}"
        parsed = self.service.complete_json(self.system_prompt, payload, cache_tag)
        entries = parsed.get("matches", []) if isinstance(parsed, dict) else []
        results: List[Dict[str, Any]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            if "left" not in entry or "right" not in entry:
                continue
            results.append(entry)
        return results


class LLMRelationResolver:
    def __init__(self, service: LLMService) -> None:
        self.matcher = LLMBucketMatcher(
            service,
            system_prompt=LLM_SYSTEM_PROMPT,
        )

    def resolve(
        self,
        strs_a: list[str],
        strs_b: list[str],
    ) -> List[Tuple[List[str], List[str]]]:
        left_buckets = group_names_by_layer(strs_a)
        right_buckets = group_names_by_layer(strs_b)
        name_pairs = match_layer_name_pairs(
            self.matcher,
            left_buckets,
            right_buckets,
        )
        return name_pairs


def extract_json_payload(raw_text: str) -> Dict[str, Any]:
    raw_text = raw_text.strip()
    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`\n ")
        if raw_text.startswith("json"):
            raw_text = raw_text[4:].lstrip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


LLM_SYSTEM_PROMPT = r"""
You are a compiler and deep learning systems expert.

You align transformer parameter tensors across two computation graphs that implement the SAME
transformer layer, but may use different parameter layouts and naming conventions.

The input JSON contains:
- "left": parameter entries from graph A
- "right": parameter entries from graph B

Each entry may include a name and optional metadata such as tensor shape.

Your task:
- Match parameters based on FUNCTIONAL ROLE, shape, and common transformer conventions.
- Most parameters should be matched one-to-one.
- Certain parameters may be **fused or split** (e.g., Q/K/V, gate_up/gate_down, or other combined tensors). 
  - In such cases, allow **one-to-many or many-to-one** matches.
- Include a "confidence" score between 0 and 1 for each match.

Output ONLY valid JSON in the following format:

{
  "matches": [
    {
      "left": ["<one or more names from left>"],
      "right": ["<one or more names from right>"],
      "confidence": <number between 0 and 1>
    }
  ]
}

Rules:
- Only group multiple names together when they are functionally fused or split.
- Do NOT group unrelated parameters.
- Do NOT invent names not present in the input.
- Prefer using tensor shapes, head_dim, hidden_dim, and common transformer conventions.
- Do NOT output any text outside JSON.
"""


NO_LAYER_BUCKET = "no_layer"
LAYER_BUCKET_PREFIX = "layer_"


def build_default_llm_service(cache_path: str | Path | None = None) -> LLMService:
    return LLMService(cache_path=cache_path)


def bucket_for_layer(layer: Optional[int]) -> str:
    return f"{LAYER_BUCKET_PREFIX}{layer}" if layer is not None else NO_LAYER_BUCKET


def bucket_label(bucket: str) -> str:
    if bucket == NO_LAYER_BUCKET:
        return "No-layer tensors"
    if bucket.startswith(LAYER_BUCKET_PREFIX):
        return f"Layer {bucket.split('_', 1)[1]}"
    return bucket


def layer_sort_key(bucket: str) -> Tuple[int, float]:
    if bucket == NO_LAYER_BUCKET:
        return (1, 0.0)
    if bucket.startswith(LAYER_BUCKET_PREFIX):
        try:
            value = float(bucket.split("_", 1)[1])
        except ValueError:
            value = float("inf")
        return (0, value)
    return (2, float("inf"))


def group_names_by_layer(names: Set[str]) -> Dict[str, List[str]]:
    buckets: Dict[str, List[str]] = {}
    for name in sorted(names):
        layer = parse_layer(name)
        bucket = bucket_for_layer(layer)
        buckets.setdefault(bucket, []).append(name)
    return buckets


def match_layer_name_pairs(
    matcher: LLMBucketMatcher,
    left_buckets: Dict[str, List[str]],
    right_buckets: Dict[str, List[str]],
) -> List[Tuple[List[str], List[str]]]:
    def _normalize_group(raw: Any) -> List[str]:
        if isinstance(raw, str):
            return [raw]
        if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            return raw
        return []

    def _match_bucket(
        label: str,
        left_names: List[str],
        right_names: List[str],
    ) -> List[Tuple[List[str], List[str]]]:
        left_available_set = set(left_names)
        right_available_set = set(right_names)
        bucket_used_left: Set[str] = set()
        bucket_used_right: Set[str] = set()
        bucket_matches: List[Tuple[List[str], List[str]]] = []
        matches = matcher.match(label, left_names, right_names)
        for entry in matches:
            left_group = _normalize_group(entry.get("left"))
            right_group = _normalize_group(entry.get("right"))
            if not left_group or not right_group:
                continue
            if any(name not in left_available_set for name in left_group) or any(
                name not in right_available_set for name in right_group
            ):
                continue
            if any(name in bucket_used_left for name in left_group) or any(
                name in bucket_used_right for name in right_group
            ):
                continue
            bucket_used_left.update(left_group)
            bucket_used_right.update(right_group)
            bucket_matches.append((left_group, right_group))
        return bucket_matches

    bucket_order = sorted(
        set(left_buckets.keys()) & set(right_buckets.keys()), key=layer_sort_key
    )
    bucket_jobs: List[Tuple[str, str, List[str], List[str]]] = []
    for bucket in bucket_order:
        left_available = left_buckets.get(bucket, [])
        right_available = right_buckets.get(bucket, [])
        if not left_available or not right_available:
            continue
        bucket_jobs.append(
            (bucket, bucket_label(bucket), left_available, right_available)
        )

    if not bucket_jobs:
        return []

    raw_results: Dict[int, List[Tuple[List[str], List[str]]]] = {}
    if len(bucket_jobs) == 1:
        _, label, left_names, right_names = bucket_jobs[0]
        raw_results[0] = _match_bucket(label, left_names, right_names)
    else:
        max_workers = min(10, len(bucket_jobs)) or 1
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_index: Dict[concurrent.futures.Future, int] = {}
            for idx, (_, label, left_names, right_names) in enumerate(bucket_jobs):
                future = executor.submit(_match_bucket, label, left_names, right_names)
                future_to_index[future] = idx
            for future in concurrent.futures.as_completed(future_to_index):
                idx = future_to_index[future]
                bucket_name = bucket_jobs[idx][0]
                raw_results[idx] = future.result()

    matched_pairs: List[Tuple[List[str], List[str]]] = []
    used_left: Set[str] = set()
    used_right: Set[str] = set()
    for idx in range(len(bucket_jobs)):
        for left_group, right_group in raw_results.get(idx, []):
            if any(name in used_left for name in left_group) or any(
                name in used_right for name in right_group
            ):
                continue
            used_left.update(left_group)
            used_right.update(right_group)
            matched_pairs.append((left_group, right_group))

    return matched_pairs


def parse_layer(name: str) -> Optional[int]:
    m = re.search(r"modules_(\d+)_modules", name)
    if m is None:
        m = re.search(r"layers\.(\d+)\.", name)
    if m is None:
        m = re.search(r"\.(\d+)\.", name)
    return int(m.group(1)) if m else None
