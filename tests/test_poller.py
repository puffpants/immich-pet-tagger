"""Tests for poller helpers, in particular the poll cursor advance logic."""
import poller


def test_advance_ms_increments_millisecond():
    assert poller._advance_ms("2026-07-25T14:35:03.549Z") == "2026-07-25T14:35:03.550Z"


def test_advance_ms_rolls_over_second():
    assert poller._advance_ms("2026-07-25T14:35:03.999Z") == "2026-07-25T14:35:04.000Z"


def test_advance_ms_rolls_over_day():
    assert poller._advance_ms("2026-07-25T23:59:59.999Z") == "2026-07-26T00:00:00.000Z"


def test_advance_ms_result_excludes_source_asset():
    """The whole point: an inclusive createdAfter/takenAfter filter using the
    advanced cursor must not match an asset with the original timestamp."""
    original = "2026-07-25T14:35:03.549Z"
    advanced = poller._advance_ms(original)
    assert advanced > original


# ---------------------------------------------------------------------------
# classify_outcome
# ---------------------------------------------------------------------------

def test_classify_outcome_unknown():
    assert poller.classify_outcome("unknown", 0.99, "2026-06-01T00:00:00Z", {}) == "unknown"


def test_classify_outcome_out_of_range_beats_low_confidence():
    """A low-confidence guess for a pet who was not even in range on that date must
    be dropped as out_of_range, not surfaced as a low-confidence review candidate."""
    cfg = {"since": "2025-01-01", "until": "2025-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "out_of_range"


def test_classify_outcome_out_of_range_beats_confident():
    cfg = {"since": "2025-01-01", "until": "2025-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.95, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "out_of_range"


def test_classify_outcome_low_confidence_when_in_range():
    cfg = {"since": "2025-01-01", "until": "2027-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "low_confidence"


def test_classify_outcome_confident_when_in_range():
    cfg = {"since": "2025-01-01", "until": "2027-12-31"}
    outcome = poller.classify_outcome("Dobby", 0.95, "2026-06-01T00:00:00Z", cfg, threshold=0.8)
    assert outcome == "confident"


def test_classify_outcome_no_date_bounds_never_out_of_range():
    outcome = poller.classify_outcome("Dobby", 0.67, "2026-06-01T00:00:00Z", {}, threshold=0.8)
    assert outcome == "low_confidence"


def _stub_scan(monkeypatch, assets, thumb):
    import classifier as clf_mod
    import data
    import embedder as emb
    import immich as imm
    import inference

    monkeypatch.setattr(data, "load_config", lambda dd: {"Rex": {"person_id": "p1"}})
    monkeypatch.setattr(data, "load_pet_refs", lambda name, dd: ["ref"])
    monkeypatch.setattr(data, "load_negatives", lambda dd: [])
    monkeypatch.setattr(clf_mod, "build_classifier", lambda *a: (["Rex"], None, None))
    monkeypatch.setattr(imm, "fetch_assets_taken_after", lambda since, before: assets)
    monkeypatch.setattr(emb, "fetch_thumbnail", thumb)
    monkeypatch.setattr(emb, "save_embed_cache", lambda: None)
    monkeypatch.setattr(inference, "describe_model_failure", lambda before: None)


def test_scan_counts_processed_for_every_outcome(tmp_path, monkeypatch):
    """processed counts each finished asset, whether it had no thumbnail or raised."""
    assets = [(f"a{i}", "2026-01-02T00:00:00.000Z") for i in range(5)]

    def thumb(aid):
        if aid == "a0":
            raise RuntimeError("boom")
        return None

    _stub_scan(monkeypatch, assets, thumb)
    counts: dict = {}
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert counts["fetched"] == 5
    assert counts["processed"] == 5
    assert counts["no_thumb"] == 4
    assert counts["failed"] == 1


def test_scan_processed_is_live_during_scan(tmp_path, monkeypatch):
    """The shared counts dict exposes progress while assets are still being processed."""
    assets = [(f"a{i}", "2026-01-02T00:00:00.000Z") for i in range(3)]
    counts: dict = {}
    seen = []

    def thumb(aid):
        seen.append((counts.get("fetched"), counts.get("processed")))
        return None

    import embedder as emb
    monkeypatch.setattr(emb, "SCAN_WORKERS", 1)
    _stub_scan(monkeypatch, assets, thumb)
    poller.run_poll_cycle(str(tmp_path), live_counts=counts, manual=True, scan_since="2026-01-01T00:00:00.000Z")

    assert all(total == 3 for total, _ in seen)
    assert seen[0][1] == 0
    assert counts["processed"] == 3


def test_processed_is_not_persisted_to_poll_status(tmp_path, monkeypatch):
    import data
    assets = [("a0", "2026-01-02T00:00:00.000Z")]
    _stub_scan(monkeypatch, assets, lambda aid: None)
    poller.run_poll_cycle(str(tmp_path), live_counts={}, manual=True, scan_since="2026-01-01T00:00:00.000Z")
    status = data.load_poll_status(tmp_path)
    assert status["counts"]["fetched"] == 1
    assert "processed" not in status["counts"]



def test_poll_cycle_continues_when_one_account_fails(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import data
    import immich as imm

    accounts = [
        SimpleNamespace(index=1, name="Primary", api_key="key-1"),
        SimpleNamespace(index=2, name="Partner", api_key="key-2"),
    ]
    monkeypatch.setattr(imm, "get_accounts", lambda: accounts)
    monkeypatch.setattr(imm, "get_owner_id", lambda account=None: f"owner-{(account or imm.get_current_account()).index}")
    monkeypatch.setattr(imm, "accessible_person_ids", lambda account=None: {"shared-person"})
    monkeypatch.setattr(data, "load_config", lambda dd: {"Dobby": {"person_id": "shared-person"}})

    visited = []

    def fake_account_scan(dd, counts, *args, account_suffix=None, accessible_person_ids=None):
        account = imm.get_current_account()
        visited.append(account.name)
        if account.index == 1:
            raise RuntimeError("primary API temporarily unavailable")

    monkeypatch.setattr(poller, "_run_poll_cycle", fake_account_scan)
    poller.run_poll_cycle(str(tmp_path), live_counts={})

    assert visited == ["Primary", "Partner"]
    status = data.load_poll_status(tmp_path)
    assert status["status"] == "idle"
    assert status["warnings"] == ["Primary: primary API temporarily unavailable"]


def test_poll_cycle_scans_account_when_only_some_pet_people_are_shared(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import data
    import immich as imm

    accounts = [
        SimpleNamespace(index=1, name="Primary", api_key="key-1"),
        SimpleNamespace(index=2, name="Partner", api_key="key-2"),
    ]
    config = {
        "Sully": {"person_id": "sully-id"},
        "Brookie": {"person_id": "brookie-id"},
        "Nico": {"person_id": "nico-id"},
    }
    visible_by_account = {
        1: {"sully-id", "brookie-id", "nico-id"},
        2: {"sully-id"},
    }
    monkeypatch.setattr(imm, "get_accounts", lambda: accounts)
    monkeypatch.setattr(imm, "get_owner_id", lambda account=None: f"owner-{(account or imm.get_current_account()).index}")
    monkeypatch.setattr(imm, "accessible_person_ids", lambda account=None: visible_by_account[account.index])
    monkeypatch.setattr(data, "load_config", lambda dd: config)

    scanned = []

    def fake_account_scan(dd, counts, *args, account_suffix=None, accessible_person_ids=None):
        account = imm.get_current_account()
        scanned.append((account.name, accessible_person_ids))

    monkeypatch.setattr(poller, "_run_poll_cycle", fake_account_scan)
    poller.run_poll_cycle(str(tmp_path), live_counts={})

    assert scanned == [
        ("Primary", visible_by_account[1]),
        ("Partner", visible_by_account[2]),
    ]
    status = data.load_poll_status(tmp_path)
    assert status["status"] == "idle"
    assert status["warnings"] == [
        "Partner: People are not shared or readable for Brookie, Nico; predictions for those pets will be skipped."
    ]


def test_poll_cycle_does_not_advance_account_when_no_pet_people_are_shared(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import data
    import immich as imm
    import pytest

    accounts = [
        SimpleNamespace(index=1, name="Primary", api_key="key-1"),
        SimpleNamespace(index=2, name="Partner", api_key="key-2"),
    ]
    config = {"Sully": {"person_id": "sully-id"}}
    monkeypatch.setattr(imm, "get_accounts", lambda: accounts)
    monkeypatch.setattr(imm, "get_owner_id", lambda account=None: f"owner-{(account or imm.get_current_account()).index}")
    monkeypatch.setattr(imm, "accessible_person_ids", lambda account=None: set() if account.index == 2 else {"sully-id"})
    monkeypatch.setattr(data, "load_config", lambda dd: config)

    scanned = []

    def fake_account_scan(dd, counts, *args, account_suffix=None, accessible_person_ids=None):
        scanned.append(imm.get_current_account().name)

    monkeypatch.setattr(poller, "_run_poll_cycle", fake_account_scan)
    with pytest.raises(RuntimeError, match="No configured Immich account could be scanned"):
        poller.run_poll_cycle(str(tmp_path), live_counts={})

    assert scanned == ["Primary"]
    status = data.load_poll_status(tmp_path)
    assert status["status"] == "error"
    assert "Partner: None of the configured pet People are accessible" in status["error"]



def test_scan_skips_face_write_for_unshared_person_but_keeps_classifier_class(tmp_path, monkeypatch):
    from PIL import Image
    import classifier as clf_mod
    import data
    import detector as det
    import embedder as emb
    import immich as imm
    import inference

    monkeypatch.setattr(data, "load_config", lambda dd: {
        "Sully": {"person_id": "sully-id"},
        "Brookie": {"person_id": "brookie-id"},
    })
    monkeypatch.setattr(data, "load_pet_refs", lambda name, dd: ["ref"])
    monkeypatch.setattr(data, "load_negatives", lambda dd: [])
    built = []
    monkeypatch.setattr(
        clf_mod, "build_classifier",
        lambda names, refs, negatives: (built.append(list(names)) or list(names), object(), object()),
    )
    monkeypatch.setattr(clf_mod, "classify", lambda *args: ("Brookie", 0.99))
    monkeypatch.setattr(imm, "fetch_assets_taken_after", lambda since, before: [
        ("partner-photo", "2026-01-02T00:00:00.000Z")
    ])
    monkeypatch.setattr(emb, "fetch_thumbnail", lambda aid: Image.new("RGB", (32, 32)))
    monkeypatch.setattr(emb, "crop_animals", lambda img, conf: [])
    monkeypatch.setattr(emb, "embed_image", lambda img: object())
    monkeypatch.setattr(emb, "store_crops", lambda aid, crops: None)
    monkeypatch.setattr(emb, "reset_batch_stats", lambda: None)
    monkeypatch.setattr(emb, "get_avg_batch_size", lambda: 1.0)
    monkeypatch.setattr(emb, "save_embed_cache", lambda: None)
    monkeypatch.setattr(inference, "model_error_count", lambda: 0)
    monkeypatch.setattr(inference, "describe_model_failure", lambda before: None)
    monkeypatch.setattr(det, "YOLO_CONF", 0.25)
    monkeypatch.setattr(imm, "fetch_asset_face_person_ids", lambda aid: set())
    face_writes = []
    monkeypatch.setattr(imm, "post_face_sync", lambda *args: face_writes.append(args) or "face-id")
    monkeypatch.setattr(emb, "SCAN_WORKERS", 1)

    counts = {"person_access_skipped": 0}
    poller._run_poll_cycle(
        tmp_path, counts, manual=True, scan_since="2026-01-01T00:00:00.000Z",
        accessible_person_ids={"sully-id"},
    )

    assert built == [["Sully", "Brookie"]]
    assert face_writes == []
    assert counts["person_access_skipped"] == 1
