"""Phase 4 tests: CoachAnalyzer, DrillGenerator, and FastAPI trainer endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from trainer_app.server import app


client = TestClient(app)


def test_index_and_status_endpoint():
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "长沙麻将训练器" in r_idx.text

    r_st = client.get("/api/status")
    assert r_st.status_code == 200
    data = r_st.json()
    assert data["rule_version"] == "1.0"
    assert len(data["tiers"]) >= 5


def test_sparring_lifecycle_hint_undo_and_review():
    # 1. Start a new game
    r_new = client.post(
        "/api/game/new",
        json={"opponent_tier": "wb_ev", "intercept_blunder": True, "show_hint": True, "dealer": 0},
    )
    assert r_new.status_code == 200
    st = r_new.json()
    sid = st["session_id"]
    assert len(st["players"]) == 4
    assert len(st["legal_actions"]) > 0
    assert "shanten" in st["telemetry"]
    assert isinstance(st.get("wall_stack_sizes"), list)
    assert sum(st["wall_stack_sizes"]) == st["wall_remaining"]
    # Partial observability check: opponent hands must be hidden while game is active
    if not st["done"]:
        assert st["players"][1]["hand_tiles"] == []
        assert st["players"][2]["hand_tiles"] == []

    # 2. Request live hint
    r_hint = client.post("/api/game/hint", json={"session_id": sid, "show_hint": True})
    assert r_hint.status_code == 200
    hint = r_hint.json()
    assert len(hint["top_recommendations"]) >= 1

    # 3. Play top recommended action -> should NOT be intercepted (green light!)
    best_act = hint["top_recommendations"][0]["action"]
    r_act = client.post(
        "/api/game/action",
        json={"session_id": sid, "action": best_act, "force": False, "show_hint": True},
    )
    assert r_act.status_code == 200
    act_data = r_act.json()
    assert act_data["intercepted"] is False
    assert act_data["state"]["can_undo"] is True
    assert isinstance(act_data["state"].get("timeline_frames"), list)
    assert len(act_data["state"]["timeline_frames"]) >= 1
    assert sum(act_data["state"]["wall_stack_sizes"]) == act_data["state"]["wall_remaining"]

    # 4. Undo the move
    r_undo = client.post("/api/game/undo", json={"session_id": sid, "show_hint": True})
    assert r_undo.status_code == 200
    assert r_undo.json()["undone"] is True

    # 5. Play to completion using AI top recommendation (with force=True) and verify post-game review!
    cur_state = r_undo.json()["state"]
    guard = 0
    while not cur_state["done"] and guard < 120:
        recs = cur_state["telemetry"]["top_recommendations"]
        act = recs[0]["action"] if recs else cur_state["legal_actions"][0]["action"]
        resp = client.post(
            "/api/game/action",
            json={"session_id": sid, "action": act, "force": True, "show_hint": True},
        )
        assert resp.status_code == 200
        cur_state = resp.json()["state"]
        guard += 1

    assert cur_state["done"] is True
    assert cur_state["win_summary"] is not None
    rev = cur_state["win_summary"]["review"]
    assert 0 <= rev["rating_score"] <= 100
    assert rev["total_decisions"] >= 1


def test_heqie_drill_categories_and_grading():
    for cat in ("258", "dahu", "defense", "kong_haidi"):
        r_q = client.post("/api/drill/next", json={"category": cat})
        assert r_q.status_code == 200
        q = r_q.json()
        assert q["drill_id"]
        assert len(q["hand_tiles"]) > 0
        assert len(q["legal_actions"]) >= 2

        chosen = q["legal_actions"][0]["action"]
        r_ans = client.post("/api/drill/answer", json={"drill_id": q["drill_id"], "action": chosen})
        assert r_ans.status_code == 200
        ans = r_ans.json()
        ev = ans["evaluation"]
        assert ev["grade"] in ("green", "yellow", "red")
        assert len(ev["top_recommendations"]) >= 1
        assert len(ev["explanation"]) > 10
