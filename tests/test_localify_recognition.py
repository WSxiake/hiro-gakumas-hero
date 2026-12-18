"""DMM Localify 的插件配置、OCR 识别和危险按钮回归。"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from hiro.loop import comm_error
from hiro.vision.localify_rules import RULES, Recognition
from hiro.vision.localify_text import recognition, translated_boxes
from hiro.vision.ocr import Box, Text

import numpy as np
import pytest

pytestmark = pytest.mark.play_free

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "localify-recognition"
PLUGIN = "localify-recognition"


@pytest.fixture
def localify(tmp_path, monkeypatch):
    monkeypatch.setenv("HIRO_HOME", str(tmp_path))
    installed = tmp_path / "plugins" / PLUGIN
    shutil.copytree(EXAMPLE, installed)
    data = tmp_path / "plugin-data" / PLUGIN
    data.mkdir(parents=True)
    recognition.cache_clear()
    yield installed, data
    recognition.cache_clear()


def test_language_switch_from_native_panel(localify, tmp_path):
    installed, data = localify
    source = tmp_path / "genericTrans"
    source.mkdir()
    (source / "test.json").write_text(
        json.dumps({"テスト項目": "离线识别测试", "別物": "重复词", "違う物": "重复词"}, ensure_ascii=False),
        encoding="utf-8",
    )

    def panel(*events):
        requests = [
            json.dumps({"jsonrpc": "2.0", "id": n, "method": "event", "params": params})
            for n, params in enumerate(events)
        ]
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(installed / "panel.py")],
            cwd=installed,
            env={**os.environ, "HIRO_PLUGIN_DATA": str(data)},
            input="\n".join(requests) + "\n",
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        assert len(result.stdout.splitlines()) == len(events)
        assert all("result" in json.loads(line) for line in result.stdout.splitlines())

    rows = [("离线识别测试", 0.96, (44, 34, 121, 56)), ("重复词", 0.81, (2, 3, 4, 5))]
    panel({"id": "generic-trans", "value": str(source)}, {"id": "language-zh"})
    assert translated_boxes(rows) is rows  # 未同意
    manifest = json.loads((installed / "plugin.json").read_text(encoding="utf-8"))
    (installed.parent / "approved.json").write_text(
        json.dumps({PLUGIN: {"command": manifest["command"]}}), encoding="utf-8"
    )
    recognition.cache_clear()
    assert translated_boxes(rows) == [("テスト項目", *rows[0][1:]), rows[1]]
    panel({"id": "language-ja"})
    recognition.cache_clear()
    assert translated_boxes(rows) is rows


def test_communication_error_does_not_click_return_title(localify):
    installed, data = localify
    manifest = json.loads((installed / "plugin.json").read_text(encoding="utf-8"))
    (installed.parent / "approved.json").write_text(
        json.dumps({PLUGIN: {"command": manifest["command"]}}), encoding="utf-8"
    )
    (data / "recognition.json").write_text('{"mode": "zh", "terms": {}}', encoding="utf-8")
    title = ("通信错误", 0.99, (70, 950, 180, 990))
    back = ("返回标题", 0.99, (140, 1130, 270, 1170))
    retry = ("重试", 0.99, (470, 1130, 530, 1170))
    body = ("通信期间发生错误", 0.99, (50, 1020, 290, 1060))
    clicks = []

    def click(x, y):
        clicks.append((x, y))

    error = translated_boxes([title, body, back, retry], full_screen=True)
    assert comm_error.handle(error, click, sleep=lambda _: None) == "retry"
    assert clicks == [(500, 1150)]

    kicked = ("由于在其他设备上登录或访问令牌已过期，返回标题页。", 0.98, (50, 1020, 490, 1060))
    error = translated_boxes([title, kicked, back], full_screen=True)
    assert "アクセストークン" in error[1][0]
    assert comm_error.handle(error, click, sleep=lambda _: None) == "unknown"
    assert clicks == [(500, 1150)]


def localized_frame(*labels):
    rules = Recognition({"terms": {}}, {"idols": {}, "supports": {}})
    rows = [(name, 0.93, (x - 5, y - 5, x + 5, y + 5)) for name, x, y in labels]
    frame = SimpleNamespace(
        img=np.zeros((1280, 720, 3), dtype=np.uint8),
        has_dialog=False,
        texts=[Text(name, Box(*rect), conf) for name, conf, rect in rules.screen_boxes(rules.boxes(rows))],
    )
    return rules, frame


def test_rule_references():
    for cases in RULES["templates"].values():
        for case in cases if isinstance(cases, list) else [cases]:
            assert case["marker"] in RULES["markers"]
            assert set(case.get("requires", ())) <= RULES["markers"].keys()
    for rule in RULES["scoped_aliases"]:
        assert set(rule.get("requires", ())) <= RULES["markers"].keys()


@pytest.mark.parametrize(
    "context,button,target",
    [
        ([("保留へ移動", 110, 55)], "移动", "移動"),
        ([("P饮料持有上限", 150, 215), ("手持的饮料", 145, 700)], "保留", "残す"),
    ],
)
def test_same_word_outside_dialog(context, button, target):
    label = (button, 370, 1150)
    assert localized_frame(label)[1].texts[0].text == button
    assert localized_frame(*context, label)[1].texts[-1].text == target
    assert localized_frame(*context, (button, 100, 200))[1].texts[-1].text == button


@pytest.mark.parametrize("verdict", ["WIN", "LOSE"])
@pytest.mark.parametrize(
    "labels",
    [
        [("详情", 360, 380), ("详情", 360, 700), ("详情", 360, 1030), ("下一步", 360, 1160)],
        [("Pt", 240, 660), ("粉丝数", 300, 860), ("结束", 360, 1160)],
    ],
)
def test_contest_needs_result_and_active_button(verdict, labels):
    rules, f = localized_frame((verdict, 360, 70), *labels)
    name = "Localify.ContestResult"
    assert rules.template(f, name) is None
    f.img[1138:1180, 409:459] = (0, 128, 255)
    assert rules.template(f, name) == f.texts[-1]
    f.texts.pop(0)
    assert rules.template(f, name) is None


def test_settlement_then_home(monkeypatch):
    from hiro.produce import handlers
    from hiro.runtime import finish, nav
    from hiro.runtime.loop import STAY

    rt = SimpleNamespace(clock=lambda: 100, screen=Mock())

    class Core:
        def __getattr__(self, name):
            return lambda ctx: None

    home = handlers.make_handlers(Core())["home"]
    monkeypatch.setattr(handlers, "_ongoing_box", lambda: None)
    monkeypatch.setattr(nav, "at_home", lambda f: True)
    monkeypatch.setattr(finish, "_farm_result", Mock())
    _, f = localized_frame()
    rt.screen.shot.return_value = f
    assert home(rt, f, None) == STAY
    _, result = localized_frame(("培育", 510, 42), ("完成", 520, 95), ("粉丝数", 400, 200), ("下一步", 365, 1150))
    assert result.texts[1].text == "完了"
    finish.note_settlement(rt, result)
    rt.clock = lambda: 221
    assert home(rt, f, None) == STAY
    rt.clock = lambda: 110
    rt.screen.shot.return_value = SimpleNamespace(has_dialog=True)
    assert home(rt, f, None) == STAY
    rt.screen.shot.return_value = f
    assert home(rt, f, None) == finish.END
    assert home(rt, f, None) == STAY
    finish._farm_result.assert_called_once_with(rt)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("宝石", "ジュエル"),
        ("再挑战", "再挑戦"),
        ("重点练习舞蹈", "ダンスを重点的に"),
        ("营业", "営業"),
        ("还可选择2个", "あと2個選択"),
        ("1次截止", "1次まで"),
    ],
)
def test_localized_terms(raw, expected):
    _, f = localized_frame((raw, 355, 400))
    assert f.texts[0].text == expected


def test_support_filter_context():
    _, f = localized_frame(("排序·筛选", 180, 360), ("类型", 120, 630), ("援助", 470, 740), ("筛选", 500, 1020))
    assert [t.text for t in f.texts[1:]] == ["タイプ", "アシスト", "フィルタ"]
    assert localized_frame(("援助", 470, 740))[1].texts[0].text == "援助"


def test_card_change_requires_active_button():
    rules, f = localized_frame(("变换", 75, 50), ("变换", 360, 1160))
    name = "InProduce.DialogCardChange2.ButtonConfirm"
    assert rules.template(f, name) is None
    f.img[1145:1175, 285:326] = (0, 128, 255)
    assert rules.template(f, name) == f.texts[-1]
    f.texts.pop(0)
    assert rules.template(f, name) is None


@pytest.mark.parametrize("currency", ["宝石", "鑽石", "マニー", "金币"])
def test_retry_blocks_currency_even_with_ticket(monkeypatch, currency):
    from hiro.vision import localify_text
    from tests.test_nia_ticket_retry_n199 import _confirm_core

    rules, frame = localized_frame(
        ("再挑战确认", 160, 450), ("再挑战票据", 270, 800), ("取消", 210, 1160), ("确定", 500, 1160)
    )
    monkeypatch.setattr(localify_text, "recognition", lambda: rules)
    assert [t.text for t in frame.texts] == ["再挑戦確認", "再挑戦チケット", "キャンセル", "決定"]
    rows = [(t.text, t.rect.center) for t in frame.texts] + [(currency + "100", (360, 880))]
    core, btn, _, clicks = _confirm_core(monkeypatch, [rows])
    core.RETRY_JEWEL = ("ジュエル", "マニー")
    assert core._click_retry("nia-mid2", btn, [], require_cost=True) is None
    assert (500, 1160) not in clicks
    assert (210, 1160) in clicks


@pytest.mark.parametrize("case", ["start", "mid", "wrong_page", "different_line", "far"])
def test_memory_timing_fragments(case):
    a, b = ("通过期中考试/", "1次试镜后获得") if case == "mid" else ("开始时", "获得")
    labels = [(a, 400, 198), (b, 550 if case == "far" else 420, 215 if case == "different_line" else 198)]
    if case != "wrong_page":
        labels.append(("可获得技能卡", 120, 190))
    _, frame = localized_frame(*labels)
    hits = [t.text for t in frame.texts if "に獲得" in t.text]
    assert hits == {"start": ["開始時に獲得"], "mid": ["中間試験/1次オーディション後に獲得"]}.get(case, [])
