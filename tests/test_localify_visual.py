"""合成图块验证本地学习的范围与读写，不使用任何游戏截图。"""

import time
from unittest.mock import Mock

from hiro.vision import localify_visual as visual

import numpy as np
import pytest

pytestmark = [pytest.mark.play_free, pytest.mark.synthetic]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HIRO_HOME", str(tmp_path))
    monkeypatch.delenv("HIRO_LOCALIFY_LEARN", raising=False)
    visual.image_template.cache_clear()
    monkeypatch.setattr(visual, "_pending", {})
    tick = Mock(return_value=1.0)
    monkeypatch.setattr(time, "monotonic", tick)
    yield tick
    visual.image_template.cache_clear()


def action():
    img = np.zeros((1280, 720, 3), dtype=np.uint8)
    img[955:1035, 320:400] = (210, 40, 90)
    img[977:1014, 353:379] = 255
    img[1062:1099, 300:420] = 255
    return img, [("请选择行动", 0.99, (250, 850, 470, 890)), ("营业", 0.96, (330, 1060, 390, 1092))]


def test_only_learns_icon_and_can_reload(cache):
    img, rows = action()
    visual._learn(img, rows)
    assert not visual._learn_dir().exists()
    cache.return_value = 1.1
    visual._learn(img, rows)
    assert not visual._learn_dir().exists()
    cache.return_value = 1.5
    visual._learn(img.copy(), rows)
    assert [p.name for p in visual._learn_dir().iterdir()] == ["sales.png"]
    visual.image_template.cache_clear()
    assert np.array_equal(visual.image_template("sales"), img[955:1035, 320:400])
    assert visual.locate(img[840:1120], "sales", (0, 78, 720, 212)) == (360, 155)


@pytest.mark.parametrize(
    "case", ["disabled", "missing", "weak", "different", "wrong_region", "expired", "payment", "blank", "wrong_size"]
)
def test_rejects_unverified(cache, monkeypatch, case):
    img, rows = action()
    visual._learn(img, rows)
    cache.return_value = 2.0
    if case == "disabled":
        monkeypatch.setenv("HIRO_LOCALIFY_LEARN", "0")
    if case == "missing":
        rows = rows[1:]
    if case == "weak":
        rows[1] = ("营业", 0.40, rows[1][2])
    if case == "different":
        img[955:1035, 320:400] = img[955:1035, 320:400][:, ::-1].copy()
    if case == "wrong_region":
        rows[1] = ("营业", 0.99, (330, 600, 390, 650))
    if case == "expired":
        cache.return_value = 21.0
    if case == "payment":
        rows[1] = ("确定", 0.99, rows[1][2])
    if case == "blank":
        img[:] = 0
    if case == "wrong_size":
        img = img[:1150]
    visual._learn(img.copy(), rows)
    assert not visual._learn_dir().exists()


def test_bad_cache_does_not_break_matching(cache):
    visual._learn_dir().mkdir(parents=True)
    (visual._learn_dir() / "sales.png").write_bytes(b"broken")
    assert visual.image_template("sales") is None


def test_reject_failed_audition_next(cache, monkeypatch):
    monkeypatch.setattr(visual, "locate", lambda *_: (360, 1130))
    rows = [("不合格", 1.0, (40, 130, 135, 170)), ("再挑戦", 1.0, (90, 1100, 170, 1160))]
    visual.nia_boxes(np.zeros((1280, 720, 3), np.uint8), rows)
    assert "次へ" not in [t for t, _, _ in rows]


def test_only_use_visual_fallback_with_evidence(cache, monkeypatch):
    from hiro.vision import localify_text, ocr

    monkeypatch.setattr(ocr, "_raw_ocr_boxes", Mock(side_effect=RuntimeError("offline")))
    monkeypatch.setattr(localify_text, "recognition", lambda: object())
    img, rows = action()
    visual._learn(img, rows)
    cache.return_value = 1.5
    visual._learn(img.copy(), rows)
    band = img[840:1120]
    assert "営業" in {t for t, _, _ in ocr.ocr_boxes(band)}
    with pytest.raises(RuntimeError, match="offline"):
        ocr.ocr_boxes(np.zeros_like(band))
    monkeypatch.setattr(localify_text, "recognition", lambda: None)
    with pytest.raises(RuntimeError, match="offline"):
        ocr.ocr_boxes(band)


def test_same_frame_cannot_repair_broken_cache(cache):
    img, rows = action()
    target = visual._learn_dir() / "sales.png"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"broken")
    visual._learn(img, rows)
    cache.return_value = 2.0
    visual._learn(img, rows)
    assert target.read_bytes() == b"broken"
    visual._learn(img.copy(), rows)
    assert visual.image_template("sales") is not None


@pytest.mark.parametrize("heading", [["不 合格"], ["不", "合格"], ["合格", "败退"], ["合格"]])
def test_result_guards_both_paths(cache, monkeypatch, heading):
    from types import SimpleNamespace

    from hiro.vision.ocr import Box, Text

    monkeypatch.setattr(visual, "locate", lambda *_: (360, 1130))
    img = np.zeros((1280, 720, 3), np.uint8)
    rows = [(t, 1.0, (40, 130, 135, 170)) for t in heading]
    rows += [("再挑戦", 1.0, (90, 1100, 170, 1160)), ("1st", 1.0, (30, 300, 90, 350)), ("2nd", 1.0, (30, 450, 90, 500))]
    frame = SimpleNamespace(img=img, texts=[Text(t, Box(*b), s) for t, s, b in rows])
    passed = heading == ["合格"]
    assert bool(visual.visual_template(frame, "Common.ButtonNext")) == passed
    visual.nia_boxes(img, rows)
    assert ("次へ" in [t for t, _, _ in rows]) == passed


@pytest.mark.parametrize("case", ["valid", "duplicate", "schedule", "missing_band"])
def test_audition_layout(case, cache):
    img = np.zeros((1280, 720, 3), np.uint8)
    for y, color in [(740, (40, 80, 240)), (857, (230, 80, 40)), (975, (40, 220, 40))]:
        img[y : y + 90, 57:663] = 255
        img[y : y + 90, 73:647] = color
    rows = [("13,000以上", 0.99, (300, 810, 450, 836)), ("11,000以上", 0.99, (300, 926, 450, 952))]
    if case == "duplicate":
        rows[1] = rows[0]
    if case == "missing_band":
        img[975:] = 0
    if case == "schedule":
        rows += [("日程", 1.0, (115, 1090, 180, 1130)), ("1次式鏡", 0.98, (429, 885, 530, 915))]
    visual.nia_boxes(img, rows)
    labels = {t for t, _, _ in rows}
    assert ("オーディションを選択してください" in labels) == (case == "valid")
    assert ("中間試験" in labels) == (case == "schedule")


@pytest.mark.parametrize("case", ["valid", "missing_check", "missing_item", "disabled"])
def test_drink_structure(case, cache):
    img = np.zeros((1280, 720, 3), np.uint8)
    img[1095:1148, 34:682] = 255
    img[1121:1202, 233:490] = (0, 100, 255)
    for y in (520, 735, 865, 995):
        img[y - 13 : y + 14, 618:645] = (0, 100, 255) if y != 520 else (180, 180, 180)
        img[y - 35 : y + 35, 70:138] = (255, 180, 100)
    if case == "missing_check":
        img[980:1010, 610:650] = 0
    if case == "missing_item":
        img[480:560, 70:138] = 0
    if case == "disabled":
        img[1121:1202, 233:490] = 100
    labels = {t for t, _, _ in visual.visual_boxes(img, [])}
    assert ("あと0個選択" in labels) == (case == "valid")


@pytest.mark.parametrize("variant", ["grid", "preview", "disabled"])
def test_guidance_controls(variant, cache):
    img = np.zeros((1280, 720, 3), np.uint8)
    img[25:135, 33:183] = 255
    img[73:92, 81:145] = (80, 200, 0)
    if variant == "grid":
        img[1006:1026, 183:537] = 128
        img[1048:1118, 570:716] = 255
        img[1045:1125, 232:488] = (0, 100, 255)
    else:
        img[759:783, 252:468] = (80, 200, 0)
        img[941:1011, 570:716] = 255
        img[1048:1118, 92:337] = 255
        if variant == "preview":
            img[1045:1125, 370:625] = (0, 100, 255)
    labels = {t for t, _, _ in visual.visual_boxes(img, [])}
    assert ("一覧に戻る" in labels) == (variant == "preview")
    assert ("カスタマイズ" in labels) == (variant == "grid")
    assert "実行" not in labels


@pytest.mark.parametrize("warning", ["消耗重试券", "AP不足", "ジュエル", "再挑战确认"])
def test_story_cannot_confirm_spending(cache, monkeypatch, warning):
    monkeypatch.setattr(
        visual,
        "locate",
        lambda img, name, *_: (100, 100) if name in {"cross", "tick", "story", "story_title"} else None,
    )
    img = np.zeros((1280, 720, 3), np.uint8)
    img[1140:1178, 442:475] = (0, 100, 255)
    assert "決定" in {t for t, _, _ in visual.visual_boxes(img, [])}
    rows = [(warning, 0.95, (50, 990, 300, 1030))]
    assert "決定" not in {t for t, _, _ in visual.visual_boxes(img, rows)}
