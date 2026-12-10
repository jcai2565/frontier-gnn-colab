"""View scorers: turn camera views + a goal into per-view "go this way" scores.

A scorer takes the views captured at one robot position (one or more headings)
and returns one :class:`ViewScore` per view, or ``None`` for a view it could
not score. Scoring several headings in one call lets the model compare
directions against each other, which is what the policy actually needs.

* :class:`ClaudeScorer` — calls Claude through the Anthropic SDK.
* ``vlm_frontier.sim2d.Sim2DOracleScorer`` — ground truth + noise, for tests
  and RL plumbing before the API key exists.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
#  Data types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CameraObservation:
    """One egocentric camera view and where it was taken."""

    position: tuple[float, float]
    """World-frame (x, y) in metres where the image was taken."""
    yaw: float
    """Camera heading in radians (0 = +x, pi/2 = +y), same convention as the graph builder."""
    hfov: float = math.radians(90.0)
    """Horizontal field of view in radians."""
    rgb: np.ndarray | None = None
    """(H, W, 3) uint8 image. Required by :class:`ClaudeScorer`; mock scorers ignore it."""
    max_range: float = 6.0
    """Distance (m) over which the view's score is projected onto graph nodes."""
    meta: dict[str, Any] = field(default_factory=dict)
    """Free-form provenance (scene id, env id, step, ...)."""


@dataclass
class GoalSpec:
    """What the robot is looking for. Text, image, or both (GOAT-style goals).

    2-D pose goals carry no visual content and are handled geometrically by the
    policy, not by a VLM.
    """

    text: str | None = None
    image: np.ndarray | None = None

    def __post_init__(self):
        if self.text is None and self.image is None:
            raise ValueError("GoalSpec needs text, an image, or both")


@dataclass
class ViewScore:
    score: float
    """[0, 1] — how promising it is to explore in this view's direction to find the goal."""
    confidence: float
    """[0, 1] — how sure the scorer is of ``score``."""
    goal_visible: bool
    reason: str = ""


class ViewScorer(Protocol):
    def score_views(self, views: Sequence[CameraObservation], goal: GoalSpec) -> list[ViewScore | None]:
        """One entry per view, in order; ``None`` where a view could not be scored."""
        ...


# ──────────────────────────────────────────────────────────────────────────────
#  Claude
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You help a mobile robot search an indoor environment it has never seen for a goal. \
You receive one or more camera views taken from the robot's current position, each \
labelled with its heading relative to the first view, plus a description and/or an \
image of the goal.

For each view, judge how promising it is to explore in that direction to find the goal soon:
- score: 0 to 1. High when the goal is visible, or when the view shows strong evidence \
that the goal is nearby or reachable that way (for example the kind of room where such \
a goal usually is, or a doorway or hallway leading toward one). Middle for open space \
with no clear evidence either way. Low for dead ends, blank walls, or areas where the \
goal is unlikely.
- confidence: 0 to 1, how sure you are of that score given what the image shows (low \
for dark, blurry or heavily occluded views).
- goal_visible: true only if an instance of the goal is actually visible in that view.
- reason: one short sentence naming the evidence.

Compare the views with each other: the robot uses their relative ranking to choose \
where to go next."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "views": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "view_index": {"type": "integer"},
                    "reason": {"type": "string"},
                    "goal_visible": {"type": "boolean"},
                    "score": {"type": "number"},
                    "confidence": {"type": "number"},
                },
                "required": ["view_index", "reason", "goal_visible", "score", "confidence"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["views"],
    "additionalProperties": False,
}

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def encode_jpeg(rgb: np.ndarray, long_edge: int = 768, quality: int = 85) -> tuple[str, tuple[int, int]]:
    """Downscale so the long edge is at most ``long_edge`` px; return (base64 JPEG, (w, h))."""
    from PIL import Image

    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    scale = long_edge / max(img.size)
    if scale < 1.0:
        img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.standard_b64encode(buf.getvalue()).decode("ascii"), img.size


def _wrap_deg(a: float) -> float:
    """Wrap to (-180, 180] so 'behind' reads +180, not -180."""
    return 180.0 - (180.0 - a) % 360.0


class ClaudeScorer:
    """Scores camera views with Claude (Anthropic Messages API, vision + structured output).

    Args:
        client: an ``anthropic.Anthropic`` client. Defaults to ``anthropic.Anthropic()``,
            which reads ``ANTHROPIC_API_KEY`` (or an ``ant auth login`` profile).
            Tests pass a client whose HTTP transport is mocked.
        model: Claude model ID.
        effort: ``output_config.effort`` — ``low`` | ``medium`` | ``high`` | ``xhigh`` | ``max``.
            Lower effort is cheaper and faster; measure on labelled views before lowering.
        use_fallbacks: on a safety-classifier refusal, let the API re-run the request
            on a fallback model inside the same call (server-side fallback beta).
            Not available in the Batches API.
        image_long_edge: images are downscaled to this many pixels on the long edge.
            Image input costs roughly ``width * height / 750`` tokens.
    """

    def __init__(
        self,
        client: Any = None,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        max_tokens: int = 8000,
        use_fallbacks: bool = True,
        image_long_edge: int = 768,
        jpeg_quality: int = 85,
    ):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.use_fallbacks = use_fallbacks
        self.image_long_edge = image_long_edge
        self.jpeg_quality = jpeg_quality

    # ── request ──────────────────────────────────────────────────────────────

    def _image_block(self, rgb: np.ndarray) -> dict:
        data, _ = encode_jpeg(rgb, self.image_long_edge, self.jpeg_quality)
        return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}

    def build_params(self, views: Sequence[CameraObservation], goal: GoalSpec) -> dict:
        """Messages API parameters for one scoring request (shared by live and batch calls)."""
        if not views:
            raise ValueError("need at least one view")
        content: list[dict] = []
        for i, v in enumerate(views):
            if v.rgb is None:
                raise ValueError(f"view {i} has no rgb image")
            rel = _wrap_deg(math.degrees(v.yaw - views[0].yaw))
            side = "" if abs(rel) < 1 or abs(abs(rel) - 180) < 1 else (" (to the left)" if rel > 0 else " (to the right)")
            content.append({"type": "text", "text": f"View {i}: heading {rel:+.0f} degrees relative to view 0{side}, "
                                                    f"horizontal field of view {math.degrees(v.hfov):.0f} degrees."})
            content.append(self._image_block(v.rgb))
        if goal.image is not None:
            content.append({"type": "text", "text": "Goal image:"})
            content.append(self._image_block(goal.image))
        goal_line = f"Goal: {goal.text}" if goal.text else "Goal: the object or place shown in the goal image."
        content.append({"type": "text", "text": f"{goal_line}\nScore every view (view_index 0 to {len(views) - 1})."})

        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # Frozen system prompt first so it can be cached; volatile images come after.
            "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": content}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
            },
        }

    def approx_input_tokens(self, views: Sequence[CameraObservation], goal: GoalSpec) -> int:
        """Rough input-token estimate (images at ~w*h/750 tokens, text at ~4 chars/token)."""
        n = len(SYSTEM_PROMPT) // 4 + 60 * len(views) + 40
        for img in [v.rgb for v in views] + ([goal.image] if goal.image is not None else []):
            h, w = np.asarray(img).shape[:2]
            s = min(1.0, self.image_long_edge / max(h, w))
            n += int(w * s * h * s / 750)
        return n + len(goal.text or "") // 4

    # ── live call ────────────────────────────────────────────────────────────

    def score_views(self, views: Sequence[CameraObservation], goal: GoalSpec) -> list[ViewScore | None]:
        import anthropic

        params = self.build_params(views, goal)
        try:
            if self.use_fallbacks:
                resp = self.client.beta.messages.create(**params, betas=[FALLBACK_BETA], fallbacks="default")
            else:
                resp = self.client.messages.create(**params)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError):
            raise  # configuration problems: fail loudly instead of silently scoring nothing
        except anthropic.BadRequestError as e:
            logger.warning("Claude rejected the request (%s); views left unscored", e.message)
            return [None] * len(views)
        except anthropic.RateLimitError:
            logger.warning("Claude rate limit persisted after SDK retries; views left unscored")
            return [None] * len(views)
        except anthropic.APIStatusError as e:
            logger.warning("Claude API error %s; views left unscored", e.status_code)
            return [None] * len(views)
        except anthropic.APIConnectionError:
            logger.warning("Could not reach the Claude API; views left unscored")
            return [None] * len(views)
        return self.parse_response(resp, len(views))

    @staticmethod
    def parse_response(resp: Any, n_views: int) -> list[ViewScore | None]:
        """Parse a Messages API response into one ``ViewScore | None`` per view."""
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            logger.warning("Claude declined to score (category=%s)", getattr(details, "category", None))
            return [None] * n_views
        if resp.stop_reason == "max_tokens":
            logger.warning("Claude hit max_tokens before finishing; raise max_tokens")
            return [None] * n_views
        texts = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        if not texts:
            return [None] * n_views
        try:
            payload = json.loads(texts[-1])
        except json.JSONDecodeError:
            logger.warning("Claude returned invalid JSON")
            return [None] * n_views

        out: list[ViewScore | None] = [None] * n_views
        for item in payload.get("views", []):
            try:
                i = int(item["view_index"])
                if 0 <= i < n_views:
                    out[i] = ViewScore(
                        score=float(np.clip(item["score"], 0.0, 1.0)),
                        confidence=float(np.clip(item["confidence"], 0.0, 1.0)),
                        goal_visible=bool(item["goal_visible"]),
                        reason=str(item.get("reason", "")),
                    )
            except (KeyError, TypeError, ValueError):
                continue
        return out

    # ── offline batch (50% price, results within 24 h) ───────────────────────

    def batch_requests(self, items: Iterable[tuple[str, Sequence[CameraObservation], GoalSpec]]) -> list:
        """Build Message Batches requests from ``(custom_id, views, goal)`` items.

        Static scenes make this the cheap path for RL: score every (viewpoint,
        heading) once offline, then look the scores up during training.
        Server-side fallbacks are not accepted by the Batches API, so refused
        items come back with ``stop_reason == "refusal"`` and parse to ``None``.
        """
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        return [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**self.build_params(views, goal)))
                for cid, views, goal in items]

    @classmethod
    def parse_batch_results(cls, results: Iterable[Any], n_views: dict[str, int]) -> dict[str, list[ViewScore | None]]:
        """Collect ``client.messages.batches.results(batch_id)`` keyed by ``custom_id``
        (results arrive in any order). Errored/expired/canceled items map to ``None``s."""
        out: dict[str, list[ViewScore | None]] = {}
        for r in results:
            n = n_views[r.custom_id]
            if r.result.type == "succeeded":
                out[r.custom_id] = cls.parse_response(r.result.message, n)
            else:
                logger.warning("batch item %s: %s", r.custom_id, r.result.type)
                out[r.custom_id] = [None] * n
        return out
