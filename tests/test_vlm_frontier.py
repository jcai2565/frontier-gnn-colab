"""Tests for the VLM frontier-scoring pipeline (no API key or network needed).

The Claude tests run the real Anthropic SDK against a mocked HTTP transport, so
they check the exact request body/headers the SDK would send and that real SDK
response objects parse correctly.
"""

import base64
import io
import json
import logging
import math

import numpy as np
import pytest
import torch

from vlm_frontier import (
    CameraObservation, ClaudeScorer, GoalSpec, NodeHeadingMemory, ViewScore, VLMFrontierPipeline,
    policy_node_features,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ──────────────────────────────────────────────────────────────────────────────
#  Memory
# ──────────────────────────────────────────────────────────────────────────────

class TestNodeHeadingMemory:
    def test_confidence_weighted_mean_and_bins(self):
        m = NodeHeadingMemory(n_bins=8, device=DEV)
        m.write(torch.tensor([5, 5, 5]), torch.tensor([2, 2, 3]),
                torch.tensor([1.0, 0.0, 0.4]), torch.tensor([3.0, 1.0, 0.5]))
        value, conf, count = m.read(torch.tensor([5, 6]))
        assert value[0, 2].item() == pytest.approx(0.75)        # (3*1 + 1*0) / 4
        assert value[0, 3].item() == pytest.approx(0.4)
        assert count[0, 2].item() == 2 and count[0, 3].item() == 1
        assert conf[0, 2].item() == pytest.approx(1 - math.exp(-4.0))
        assert value[1].abs().sum() == 0 and count[1].sum() == 0  # never written

    def test_sparse_ids_and_unknown_ids(self):
        m = NodeHeadingMemory(device=DEV)
        m.write(torch.tensor([1000, -1]), torch.tensor([0, 0]), torch.tensor([0.9, 0.9]), torch.tensor([1.0, 1.0]))
        assert m.capacity > 1000
        v = m.node_value(torch.tensor([1000, 3, 99999]))
        assert v.tolist() == pytest.approx([0.9, 0.0, 0.0])

    def test_decay_favours_recent_readings(self):
        m = NodeHeadingMemory(device=DEV, decay=0.5)
        m.write(torch.tensor([0]), torch.tensor([0]), torch.tensor([0.0]), torch.tensor([1.0]))
        m.write(torch.tensor([0]), torch.tensor([0]), torch.tensor([1.0]), torch.tensor([1.0]))
        assert m.read(torch.tensor([0]))[0][0, 0].item() == pytest.approx(1.0 / 1.5)

    def test_heading_bins_wrap(self):
        m = NodeHeadingMemory(n_bins=4, device=DEV)
        yaws = torch.tensor([0.1, math.pi / 2 + 0.1, -0.1, 2 * math.pi + 0.1])
        assert m.heading_bin(yaws).tolist() == [0, 1, 3, 0]

    def test_node_features(self):
        m = NodeHeadingMemory(n_bins=4, device=DEV)
        m.write(torch.tensor([0, 0]), torch.tensor([1, 3]), torch.tensor([0.2, 0.8]), torch.tensor([1.0, 1.0]))
        f = m.node_features(torch.tensor([0, 1]))
        assert f.shape == (2, len(NodeHeadingMemory.FEATURE_NAMES))
        best_heading = (3 + 0.5) * math.pi / 2
        assert f[0].tolist() == pytest.approx([0.8, math.cos(best_heading), math.sin(best_heading),
                                               1 - math.exp(-1), 1.0, 0.5], abs=1e-5)
        assert f[1].abs().sum().item() == 0


# ──────────────────────────────────────────────────────────────────────────────
#  Claude scorer (mocked HTTP)
# ──────────────────────────────────────────────────────────────────────────────

def _views(n=2, size=(480, 640)):
    rng = np.random.default_rng(0)
    return [CameraObservation(position=(1.0, 2.0), yaw=k * math.pi / 2,
                              rgb=rng.integers(0, 255, (*size, 3), dtype=np.uint8)) for k in range(n)]


def _message(content, stop_reason="end_turn", **extra):
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": 1500, "output_tokens": 120}, **extra}


def _scores_json(n):
    return json.dumps({"views": [{"view_index": i, "reason": f"view {i}", "goal_visible": i == 1,
                                  "score": [0.3, 1.4, 0.6][i], "confidence": 0.8} for i in range(n)]})


@pytest.fixture
def mock_claude():
    """Real ``anthropic.Anthropic`` client whose HTTP layer is a mock; records requests."""
    anthropic = pytest.importorskip("anthropic")
    try:  # anthropic >= 2 is built on httpx2; older SDKs (the py3.9 Habitat env) on httpx
        import httpx2 as http
    except ImportError:
        http = pytest.importorskip("httpx")
    state = {"requests": [], "status": 200, "body": None}

    def handler(request):
        state["requests"].append(request)
        return http.Response(state["status"], json=state["body"])

    client = anthropic.Anthropic(api_key="test-key-not-real", max_retries=0,
                                 http_client=anthropic.DefaultHttpxClient(transport=http.MockTransport(handler)))
    return client, state


class TestClaudeScorer:
    def test_request_shape_and_parse(self, mock_claude):
        client, state = mock_claude
        state["body"] = _message([{"type": "thinking", "thinking": "", "signature": "sig"},
                                  {"type": "text", "text": _scores_json(2)}])
        scorer = ClaudeScorer(client=client)
        goal = GoalSpec(text="a bed", image=np.zeros((100, 100, 3), np.uint8))
        out = scorer.score_views(_views(2, size=(960, 1280)), goal)  # large frames get downscaled

        # Parsed and clamped
        assert out[0] == ViewScore(0.3, 0.8, False, "view 0")
        assert out[1].score == 1.0 and out[1].goal_visible

        # Request: one call, beta fallback header, documented body fields
        (req,) = state["requests"]
        assert req.url.path == "/v1/messages"
        assert "server-side-fallback-2026-07-01" in req.headers["anthropic-beta"]
        body = json.loads(req.content)
        assert body["model"] == "claude-opus-5-5"
        assert body["fallbacks"] == "default"
        assert body["output_config"]["effort"] == "medium"
        assert body["output_config"]["format"]["type"] == "json_schema"
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert "thinking" not in body and "temperature" not in body
        images = [b for b in body["messages"][0]["content"] if b["type"] == "image"]
        assert len(images) == 3  # 2 views + goal image
        from PIL import Image
        img = Image.open(io.BytesIO(base64.b64decode(images[0]["source"]["data"])))
        assert img.format == "JPEG" and img.size == (768, 576)
        texts = " ".join(b["text"] for b in body["messages"][0]["content"] if b["type"] == "text")
        assert "+90 degrees" in texts and "a bed" in texts

    def test_refusal_returns_none(self, mock_claude):
        client, state = mock_claude
        state["body"] = _message([], stop_reason="refusal",
                                 stop_details={"type": "refusal", "category": None, "explanation": None})
        assert ClaudeScorer(client=client).score_views(_views(2), GoalSpec(text="a bed")) == [None, None]

    def test_bad_json_and_missing_views(self, mock_claude):
        client, state = mock_claude
        scorer = ClaudeScorer(client=client)
        state["body"] = _message([{"type": "text", "text": "not json"}])
        assert scorer.score_views(_views(2), GoalSpec(text="x")) == [None, None]
        state["body"] = _message([{"type": "text", "text": _scores_json(1)}])  # only view 0 answered
        out = scorer.score_views(_views(2), GoalSpec(text="x"))
        assert out[0] is not None and out[1] is None

    def test_api_errors(self, mock_claude, caplog):
        anthropic = pytest.importorskip("anthropic")
        client, state = mock_claude
        scorer = ClaudeScorer(client=client)
        state["status"], state["body"] = 429, {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
        with caplog.at_level(logging.WARNING):
            assert scorer.score_views(_views(1), GoalSpec(text="x")) == [None]
        state["status"], state["body"] = 401, {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}
        with pytest.raises(anthropic.AuthenticationError):
            scorer.score_views(_views(1), GoalSpec(text="x"))

    def test_without_fallbacks_uses_plain_endpoint(self, mock_claude):
        client, state = mock_claude
        state["body"] = _message([{"type": "text", "text": _scores_json(1)}])
        ClaudeScorer(client=client, use_fallbacks=False).score_views(_views(1), GoalSpec(text="x"))
        (req,) = state["requests"]
        body = json.loads(req.content)
        assert "fallbacks" not in body and "server-side-fallback" not in req.headers.get("anthropic-beta", "")

    def test_batch_requests_serialise(self, mock_claude):
        client, state = mock_claude
        state["body"] = {"id": "msgbatch_test", "type": "message_batch", "processing_status": "in_progress",
                         "request_counts": {"processing": 2, "succeeded": 0, "errored": 0, "canceled": 0, "expired": 0},
                         "created_at": "2026-12-07T00:00:00Z", "expires_at": "2026-12-08T00:00:00Z",
                         "ended_at": None, "archived_at": None, "cancel_initiated_at": None, "results_url": None}
        scorer = ClaudeScorer(client=client)
        reqs = scorer.batch_requests([("scene1-vp0", _views(2), GoalSpec(text="a bed")),
                                      ("scene1-vp1", _views(1), GoalSpec(text="a bed"))])
        client.messages.batches.create(requests=reqs)
        body = json.loads(state["requests"][0].content)
        assert [r["custom_id"] for r in body["requests"]] == ["scene1-vp0", "scene1-vp1"]
        p = body["requests"][0]["params"]
        assert p["model"] == "claude-opus-5-5" and "fallbacks" not in p
        assert p["output_config"]["format"]["type"] == "json_schema"

    def test_requires_images(self):
        with pytest.raises(ValueError):
            ClaudeScorer(client=object()).build_params([CameraObservation((0, 0), 0.0)], GoalSpec(text="x"))

    def test_token_estimate(self):
        est = ClaudeScorer(client=object()).approx_input_tokens(_views(4, size=(960, 1280)), GoalSpec(text="a bed"))
        assert 4 * 589 < est < 4 * 589 + 800  # 768x576 after downscaling ~ 589 tokens each, plus text


# ──────────────────────────────────────────────────────────────────────────────
#  Pipeline on a real GPU graph
# ──────────────────────────────────────────────────────────────────────────────

class FixedScorer:
    """Returns a fixed score per view; records calls."""

    def __init__(self, score=0.9):
        self.score, self.calls = score, 0

    def score_views(self, views, goal):
        self.calls += 1
        return [ViewScore(self.score, 1.0, False, "fixed") for _ in views]


def _open_room_graph():
    import logging as _l
    from nav_graph import NavigationGraphBuilder, NavGraphConfig
    _l.disable(_l.CRITICAL)
    grid = np.zeros((200, 200), np.int8)  # 10 m x 10 m
    grid[:3, :] = grid[-3:, :] = grid[:, :3] = grid[:, -3:] = 100
    builder = NavigationGraphBuilder(NavGraphConfig(safety_distance=0.15, global_max_candidate_edge_distance=1.5))
    result = builder.update(grid, 0.05, 0.0, 0.0, robot_xy=(5.0, 5.0), robot_yaw=0.0)
    return builder, result, grid


@cuda
class TestPipeline:
    def test_scores_land_in_view_cone_and_layer(self):
        builder, result, grid = _open_room_graph()
        scorer = FixedScorer(0.9)
        pipe = VLMFrontierPipeline(builder, scorer, GoalSpec(text="a bed"), max_workers=1)
        try:
            assert pipe.wants_capture(result, (5.0, 5.0), 0.0)
            pipe.submit([CameraObservation((5.0, 5.0), 0.0, hfov=math.radians(90), max_range=4.0)], result)
            assert not pipe.wants_capture(result, (5.0, 5.0), 0.0)  # same node + heading already requested
            assert pipe.wants_capture(result, (5.0, 5.0), math.pi)  # other heading still open
            assert pipe.poll(result, wait_all=True) == 1

            pos = result.node_positions[:, :2].cpu().numpy() - 5.0
            val = pipe.memory.node_value(result.node_ids).cpu().numpy()
            ahead = (pos[:, 0] > 0.5) & (np.abs(pos[:, 1]) < 0.5 * pos[:, 0]) & (np.hypot(*pos.T) < 3.5)
            behind = pos[:, 0] < -0.5
            assert ahead.any() and np.allclose(val[ahead], 0.9)
            assert np.all(val[behind] == 0)

            scores, names = builder.compute_layers()
            assert VLMFrontierPipeline.LAYER_NAME in names
            col = scores[:, names.index(VLMFrontierPipeline.LAYER_NAME)].cpu().numpy()
            assert col[ahead].min() > col[behind].max()

            feats, fnames = policy_node_features(result, (5.0, 5.0), pipe)
            assert feats.shape == (result.num_nodes, len(fnames)) and feats.device.type == "cuda"
        finally:
            pipe.close()

    def test_line_of_sight_blocks_projection(self):
        builder, result, grid = _open_room_graph()
        belief = grid.copy()
        belief[:, 150:153] = 100  # wall at x = 7.5 m (only in the belief, not in the graph)
        pipe = VLMFrontierPipeline(builder, FixedScorer(0.9), GoalSpec(text="x"), max_workers=1)
        try:
            pipe.submit([CameraObservation((5.0, 5.0), 0.0, max_range=4.5)], result)
            pipe.poll(result, belief=belief, resolution=0.05, wait_all=True)
            pos = result.node_positions[:, :2].cpu().numpy()
            val = pipe.memory.node_value(result.node_ids).cpu().numpy()
            assert np.any(val > 0)
            assert np.all(pos[val > 0, 0] < 7.5)  # nothing behind the wall got a score
            in_cone_behind_wall = (pos[:, 0] > 7.7) & (np.abs(pos[:, 1] - 5.0) < pos[:, 0] - 5.0)
            assert in_cone_behind_wall.any()  # the check above is not vacuous
        finally:
            pipe.close()

    def test_failed_scores_are_counted_not_applied(self):
        builder, result, _ = _open_room_graph()

        class Broken:
            def score_views(self, views, goal):
                raise RuntimeError("boom")

        pipe = VLMFrontierPipeline(builder, Broken(), GoalSpec(text="x"), max_workers=1)
        try:
            pipe.submit([CameraObservation((5.0, 5.0), 0.0)], result)
            assert pipe.poll(result, wait_all=True) == 0
            assert pipe.stats["failed_views"] == 1 and pipe.pending == 0
        finally:
            pipe.close()
