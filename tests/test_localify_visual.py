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


@pytest.fixture
def cold(monkeypatch):
    monkeypatch.setattr(visual, "image_template", lambda _: None)
    monkeypatch.setenv("HIRO_LOCALIFY_LEARN", "0")
    return np.zeros((1280, 720, 3), np.uint8)


def _frame(img, *tokens):
    from hiro.runtime.frame import Frame
    from hiro.vision.ocr import Box, Text

    f = Frame(img, 0)
    f.texts = [Text(t, Box(x - 10, y - 8, x + 10, y + 8), 0.95) for t, x, y in tokens]
    return f


@pytest.mark.parametrize(("hue", "label"), [(132, "営業"), (89, "おでかけ"), (76, "相談"), (64, "特別指導")])
@pytest.mark.parametrize("top", [99, 109])
def test_cold_action(cold, hue, label, top):
    import cv2

    band = cold[840:1120]
    band[top : top + 119, 292:428] = cv2.cvtColor(np.uint8([[[hue, 160, 240]]]), cv2.COLOR_HSV2BGR)[0, 0]
    band[top + 40 : top + 74, 344:376] = 255
    assert not visual.action_icons(band)
    band[top + 119 : top + 154, 292:428] = 255
    assert [t for t, _, _ in visual.action_icons(band)] == [label]
    cold[635:690, 606:674] = (50, 158, 250)
    cold[650:670, 620:650] = 255
    cold[705:730, 601:679] = 255
    assert visual.visual_template(_frame(cold), "InProduce.TextPDiary")
    cold[705:730] = 0
    assert not visual.visual_template(_frame(cold), "InProduce.TextPDiary")


@pytest.mark.parametrize(
    ("title", "y", "body", "left", "right", "expected"),
    [
        ("通信錯操", 974, "通信期同麦生錯涙", "返回椋題", "重式", "リトライ"),
        ("硝人", 938, "体力己満、回隻救果不会生敷。", "取消", "洗拝", "選択する"),
        ("特別指尋黠束硝込", 938, "仍要結束特別指尋帖?", "取消", "桔束", "終了する"),
        ("跳寸硝込", 938, "未銕的交流", "取消", "硝定", "決定"),
        ("排序・術迭", 366, "排序", "取消", "硝定", "フィルタ"),
    ],
)
def test_cold_dialog(cold, title, y, body, left, right, expected):
    cold[y - 25 : y + 25, 40:680] = (20, 175, 255)
    cold[1120:1200, 90:335] = 255
    cold[1120:1200, 372:630] = (0, 100, 255)
    cold[996:1056, 408:620] = 255
    f = _frame(
        cold, (title, 120, y), (body, 175, 1030), (left, 240, 1160), (right, 523, 1160), ("是杏跳泣?", 120, 1055)
    )

    def labels(rows):
        return {t for t, _, _ in visual.visual_boxes(cold, rows)}

    assert expected in labels(f.boxes)
    assert expected not in labels(f.boxes[1:])
    if y == 938:
        assert expected not in labels(f.boxes + [("消耗重试券", 1.0, (60, 980, 200, 1010))])
    cold[1120:1200, 372:630] = 120
    assert expected not in labels(f.boxes)


@pytest.mark.parametrize("title", ["最终培育评价", "不合格"])
def test_cold_result(cold, title):
    cold[1127:1167, 303:324] = 255
    f = _frame(cold, (title, 360, 196 if title != "不合格" else 680), ("結果", 200, 680), ("点击继续", 360, 1146))
    assert "TAPで次へ" in {t for t, _, _ in visual.visual_boxes(cold, f.boxes)}
    assert not visual.visual_boxes(cold, f.boxes[1:])[2:]


def test_cold_scenario(cold):
    f = _frame(cold, ("NEXT IDOL AUDITION", 360, 400), ("PRO", 200, 880))
    assert visual.visual_template(f, "Produce.LogoNia")
    f.texts.pop()
    assert not visual.visual_template(f, "Produce.LogoNia")


def test_cold_boost(cold):
    f = _frame(cold, ("获得量上升", 300, 930), ("道具", 425, 930), ("使用", 550, 960), ("使用", 650, 960))
    from hiro.runtime.opening import _boost_panel_ready

    labels = visual.visual_boxes(cold, f.boxes)
    assert "アイテム" in {t for t, _, _ in labels}
    assert _boost_panel_ready(_frame(cold, *[(t, b[0], b[1]) for t, _, b in labels]))
    assert "アイテム" not in {t for t, _, _ in visual.visual_boxes(cold, f.boxes[:-1])}


def test_cold_close(cold):
    cold[1130:1190, 245:470] = 255
    f = _frame(cold, ("领取完成", 124, 490), ("关闭", 381, 1160))
    assert visual.visual_template(f, "Common.ButtonClose")
    f.texts.pop(0)
    assert not visual.visual_template(f, "Common.ButtonClose")


def test_cold_rank(cold):
    cold[5:43, 225:289] = (0, 190, 250)
    cold[5:35, 15:111] = 180
    for x in (365, 435, 505, 575, 645):
        cold[10:26, x : x + 10] = 250
    cold[768:826, 633:693] = 245
    cold[785:805, 650:670] = 0
    assert visual.visual_template(_frame(cold), "InProduce.TextExamRankLargeFirst")
    cold[768:826] = 0
    assert not visual.visual_template(_frame(cold), "InProduce.TextExamRankLargeFirst")


def test_cold_rank_next(cold):
    cold[1098:1166, 240:480] = (0, 100, 255)
    f = _frame(cold, ("合格", 100, 150), ("下一歩", 380, 1132), ("1st", 70, 300), ("2nd", 70, 460))
    assert visual.visual_template(f, "Common.ButtonNext")
    f.texts.pop(0)
    assert not visual.visual_template(f, "Common.ButtonNext")


def test_cold_close_ocr_needs_body_and_cross(cold):
    cold[1130:1190, 245:470] = 255
    f = _frame(cold, ("額取完成", 124, 606), ("美", 381, 1160), ("×", 270, 1160), ("巳瓶取以下礼物。", 360, 685))
    assert visual.visual_template(f, "Common.ButtonClose")
    f.texts.pop()
    assert not visual.visual_template(f, "Common.ButtonClose")
