"""Localify 的位置、颜色和本机模板补识别。只补标签，不执行操作。"""

import itertools
import logging
import os
import re
import weakref
from functools import lru_cache
from pathlib import Path

from hiro.cli.home import hiro_home
from hiro.vision.localify_rules import OCR_GLYPHS, key

# Only fixed UI fragments. Never save a frame, OCR text, user names or confirmation buttons.
_ACTION_LABELS = {
    "sales": ("営業", "营业"),
    "outing": ("おでかけ", "外出"),
    "consult": ("相談", "咨询"),
    "special_action": ("特別指導", "特别指导"),
}
_LEARN_SIZE = dict.fromkeys(_ACTION_LABELS, (80, 80))
_LEARN_SIZE.update(sg_teacher=(60, 54), sg_menu=(132, 22), keep_arrow=(46, 40), nia_select_cn=(108, 28))
_pending = {}
_log = logging.getLogger(__name__)


def _learn_dir():
    return hiro_home() / "plugin-data" / "localify-recognition" / "visual-v1"


def _remember(name, tile, frame):
    import tempfile
    import time

    import cv2

    if name not in _LEARN_SIZE or tile.shape != (*_LEARN_SIZE[name][::-1], 3):
        return
    if image_template(name) is not None or tile.std(axis=(0, 1)).max() < 18:
        return
    now = time.monotonic()
    previous = _pending.get(name)
    if previous is None or now - previous[0] > 15:
        _pending[name] = (now, tile.copy(), weakref.ref(frame))
        return
    if previous[2]() is frame or now - previous[0] < 0.25:
        return
    _pending.pop(name, None)
    if cv2.matchTemplate(tile, previous[1], cv2.TM_CCOEFF_NORMED)[0, 0] < 0.96:
        return
    folder = _learn_dir()
    target = folder / (name + ".png")
    # 仅修复本机学习目录中的坏缓存，保留有效模板及插件自带文件。
    if target.exists() and _decode(target, name) is not None:
        return
    ok, data = cv2.imencode(".png", tile)
    if not ok:
        return
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data.tobytes())
        except OSError:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if not target.exists() or _decode(target, name) is None:
            tmp.replace(target)
            image_template.cache_clear()
            _log.debug("Localify 已更新本地图块 %s", name)
    finally:
        tmp.unlink(missing_ok=True)


def _learn(image, rows):
    if os.environ.get("HIRO_LOCALIFY_LEARN") == "0" or not rows or image.shape != (1280, 720, 3):
        return

    def has(words, region):
        left, top, right, bottom = region
        return any(
            score >= 0.90
            and key(t) in words
            and left <= (b[0] + b[2]) // 2 <= right
            and top <= (b[1] + b[3]) // 2 <= bottom
            for t, score, b in rows
        )

    # 这些日文字形误读只有在相应版面和区域内才作为佐证，不加入全局词典。
    if has(("特別指導", "特别指导"), (34, 24, 181, 72)) or has(
        ("自定义菜单", "カスタマイズメニュー", "自定丈菜単"), (245, 440, 475, 790)
    ):
        layout = _guidance_panel(image)
        if layout:
            menu = layout[2]
            menu_ok = menu and has(
                ("自定义菜单", "カスタマイズメニュー", "自定丈菜単"), (245, menu[1] - 18, 475, menu[1] + 18)
            )
            if menu_ok or has(("特別指導", "特别指导"), (34, 24, 181, 72)):
                _remember("sg_teacher", image[73:127, 81:141], image)
            if menu_ok:
                _remember("sg_menu", image[menu[1] - 11 : menu[1] + 11, 294:426], image)
    if has(("保留", "残す"), (335, 1125, 440, 1195)) and _drink_panel(image) and drink_layout(image):
        _remember("keep_arrow", image[1140:1180, 249:295], image)
    if (
        has(("选择试镜", "洗怪式鏡", "オーディションを選択してください"), (265, 555, 455, 650))
        and _audition_panel(image)
        and _tiers(rows) >= 2
    ):
        _remember("nia_select_cn", image[583:611, 306:414], image)
    if not has(("P手帳", "P手账", "P手縣"), (575, 610, 715, 740)) and not has(
        ("请选择行动", "行動を選択してください", "请选择行動"), (160, 790, 560, 925)
    ):
        return
    for t, score, (x1, y1, x2, y2) in rows:
        x = (x1 + x2) // 2
        if score < 0.90 or not 80 <= x <= 640 or not 1060 <= (y1 + y2) // 2 <= 1098:
            continue
        for name, words in _ACTION_LABELS.items():
            if key(t) not in words or not _light(image, (x - 60, 1062, 120, 37)):
                continue
            if _coverage(image, (x - 40, 955, 80, 80), (0, 90, 130), (179, 255, 255)) > 0.58:
                _remember(name, image[955:1035, x - 40 : x + 40], image)


@lru_cache(maxsize=64)
def image_template(name):
    if name.startswith("InProduce."):
        from hiro.vision.ui_templates import PACK

        path = PACK / (name + ".png")
    else:
        path = hiro_home() / "plugins" / "localify-recognition" / "visual" / (name + ".png")
        if name in _LEARN_SIZE:
            packaged = _decode(path, name)
            if packaged is not None:
                return packaged
            path = _learn_dir() / (name + ".png")
    return _decode(path, name)


def _decode(path, name):
    import cv2
    import numpy as np

    if not path.is_file():
        return None
    try:
        if not 0 < path.stat().st_size <= 512 * 1024:
            return None
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None
    if image is None or image.std(axis=(0, 1)).max() < 5:
        return None
    if path.parent.name == "visual-v1" and image.shape[:2] != _LEARN_SIZE[name][::-1]:
        return None
    if name == "InProduce.ButtonIconStudyDanceHif" and image is not None:
        # 只匹配授课标志，右下角的属性由原有逻辑读取。
        return image[29:91, 5:78] if image.shape[0] >= 91 and image.shape[1] >= 78 else None
    return image


def locate(image, name, region, minimum=0.86):
    import cv2

    template = image_template(name)
    left, top, right, bottom = region
    patch = image[top:bottom, left:right]
    if template is None or any(a < b for a, b in zip(patch.shape, template.shape)):
        return None
    scores = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if not minimum <= score <= 1:
        return None
    return (left + x + template.shape[1] // 2, top + y + template.shape[0] // 2)


def orange_button(image):
    import cv2

    hsv = cv2.cvtColor(image[1140:1178, 442:475], cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (4, 135, 195), (30, 255, 255)).mean() > 200


def _action_shapes(band):
    """720 宽的行动栏。只接受带白色图案、白底标签的完整圆角卡片。"""
    import cv2

    if band.shape != (280, 720, 3):
        return []
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    hits = []
    for label, lo, hi in (("営業", 125, 142), ("おでかけ", 84, 95), ("相談", 71, 81), ("特別指導", 57, 68)):
        mask = cv2.inRange(hsv, (lo, 70, 145), (hi, 255, 255))
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if not (92 <= y <= 112 and 129 <= w <= 144 and 112 <= h <= 126):
                continue
            cx = x + w // 2
            if _coverage(band, (cx - 57, y + h + 2, 114, 31), (0, 0, 221), (179, 45, 255)) < 0.58:
                continue
            if not 0.60 < mask[y : y + h, x : x + w].mean() / 255 < 0.96:
                continue
            if 0.08 < _coverage(band, (cx - 36, y + 21, 72, 72), (0, 0, 204), (179, 50, 255)) < 0.43:
                hits.append((label, cx, y + h + 20))
    return hits


def _diary_shape(frame):
    image = frame.img
    # 手账封面随剧本变色，使用图案、色块和标签的相对位置。
    for x, y in ((640, 664), (640, 682), (632, 664)):
        if (
            0.42 < _coverage(image, (x - 34, y - 29, 68, 58), (0, 66, 160), (179, 255, 255)) < 0.92
            and _coverage(image, (x - 34, y - 29, 68, 58), (0, 0, 208), (179, 52, 255)) > 0.08
            and _coverage(image, (x - 39, y + 41, 78, 25), (0, 0, 220), (179, 44, 255)) > 0.52
        ):
            return bool(action_icons(image[840:1120]))
    # 浅色封面要求手账文字和可识别的行动图标同时存在。
    return bool(_action_shapes(image[840:1120])) and _has(frame.boxes, (578, 614, 710, 755), "P手[账帳縣]", 0.65)


def _has(rows, region, pattern, minimum=0.55):
    x, y, right, bottom = region
    return any(
        score >= minimum
        and x <= (a + c) // 2 <= right
        and y <= (b + d) // 2 <= bottom
        and re.fullmatch(pattern, key(text), re.I)
        for text, score, (a, b, c, d) in rows
    )


def _header(image, y):
    return _coverage(image, (416, y - 12, 180, 24), (10, 65, 178), (35, 255, 255)) > 0.80


def _pair(image):
    return _light(image, (104, 1131, 218, 52)) and _warm(image, (375, 1128, 230, 60))


def _result_strip(image):
    return (
        _coverage(image, (200, 1125, 320, 48), (0, 0, 0), (179, 255, 100)) > 0.68
        and _coverage(image, (292, 1127, 136, 40), (0, 0, 175), (179, 70, 255)) > 0.08
    )


def _anchored_dialog(image, rows):
    # OCR 异体只允许在指定弹窗内组合出现。没有对应正文时不补确认。
    if not _pair(image):
        return

    def has(region, pattern):
        return _has(rows, region, pattern)

    left = (145, 1120, 318, 1208)
    right = (435, 1120, 625, 1208)
    cancel = has(left, "取消|キャンセル")
    ok = has(right, "确定|確定|硝定|決定")
    if cancel and _header(image, 366) and has((40, 326, 300, 404), "排序[・·.]?(筛选|篩選|術迭)|ソート・フィルタ"):
        if has((110, 998, 274, 1054), "排序|ソート") and _light(image, (415, 997, 190, 57)):
            add_label(rows, "ソート・フィルタ", 130, 366)
            add_label(rows, "キャンセル", 240, 1160)
            add_label(rows, "フィルタ", 514, 1030)
            if ok:
                add_label(rows, "決定", 523, 1160)
        return
    if any(re.search("再挑|消耗|消費|ジュエル|宝石|钻石|購入|购买|AP不足", key(t)) for t, _, _ in rows):
        return
    if _header(image, 974) and has((35, 948, 260, 998), "通信(错误|錯誤|錯操|エラー)"):
        if (
            has((40, 1010, 440, 1095), "通信期间发生错误。?|通信期同麦生錯涙|通信中にエラーが発生しました。?")
            and has(left, "返回[标標椋][题題]|タイトルへ")
            and has(right, "重试|重試|重式|リトライ")
        ):
            add_label(rows, "通信エラー", 128, 973)
            add_label(rows, "リトライ", 523, 1159)
        return
    if not cancel or not _header(image, 938):
        return
    title, body = (35, 905, 365, 969), (40, 984, 460, 1100)
    if (
        ok
        and has(title, "跳过确认|跳過確認|跳寸硝込|スキップ確認")
        and has(body, "未[读讀銕]的交流|未読のコミュ")
        and has(body, r"是否跳过\??|是杏跳泣\?|スキップしますか\?")
    ):
        add_label(rows, "スキップ確認", 119, 937)
        add_label(rows, "キャンセル", 240, 1159)
        add_label(rows, "決定", 523, 1159)
    elif (
        has(title, "确认|確認|硝人")
        and has(body, "体力[己已][满満滿].{0,10}不会生[效敷]。?")
        and has(right, "选择|選擇|選択する|洗拝|洗梓")
    ):
        add_label(rows, "体力已满,回复效果不会生效。", 216, 1018)
        add_label(rows, "キャンセル", 240, 1159)
        add_label(rows, "選択する", 523, 1159)
    elif (
        has(title, "特别指导结束确认|特別指導終了確認|特別指尋黠束硝込")
        and has(body, r"仍要(结束特别指导吗|結束特別指尋帖)\??")
        and has(right, "结束|結束|桔束|終了する")
    ):
        add_label(rows, "特別指導終了確認", 184, 938)
        add_label(rows, "終了する", 523, 1160)


def _anchored_result(image, rows):
    if not _result_strip(image) or not _has(rows, (230, 1100, 490, 1195), "点击继续|點擊繼續|点盂継銕?|TAPで次へ"):
        return
    if _has(rows, (145, 110, 575, 274), "最终培育评价|最終育成評価|最冬塔育坪併") or (
        _has(rows, (100, 590, 300, 780), "结果|結果") and _has(rows, (320, 590, 560, 780), "不合格")
    ):
        add_label(rows, "TAPで次へ", 360, 1147)


def _rank_first(image):
    # NIA 横向排名条的首位金底、左上回合数、右侧 SKIP。按钮在两种窗口比例下有 14px 偏移。
    if _coverage(image, (225, 5, 64, 38), (13, 62, 98), (34, 255, 255)) < 0.45:
        return False
    if _coverage(image, (15, 5, 96, 30), (0, 0, 100), (179, 70, 255)) < 0.65:
        return False
    # 同一行右半必须还能看到排名数字的浅色笔画。
    if (
        sum(
            0.015 < _coverage(image, (x, 7, 44, 32), (0, 0, 165), (179, 75, 255)) < 0.53
            for x in (365, 435, 505, 575, 645)
        )
        < 3
    ):
        return False
    for y in (783, 797):
        if (
            _coverage(image, (633, y - 29, 60, 58), (0, 0, 155), (179, 46, 255)) > 0.68
            and 0.07 < _coverage(image, (637, y - 22, 51, 49), (0, 0, 0), (179, 90, 130)) < 0.29
        ):
            return True
    return False


def action_icons(band):
    hits = _action_shapes(band)
    for icon, label in (("special_action", "特別指導"), ("sales", "営業"), ("outing", "おでかけ"), ("consult", "相談")):
        point = locate(band, icon, (0, 78, 720, 212), 0.88)
        if point and not any(abs(point[0] - cx) < 65 for _, cx, _ in hits):
            x, y = point
            hits.append((label, x, y + 83))
    gift = locate(band, "InProduce.ButtonIconGift", (0, 78, 720, 212))
    if gift:
        hits.append(("差し入れ", gift[0], gift[1] + 83))
    rest = locate(band, "InProduce.Rest", (540, 0, 720, 230))
    if rest:
        hits.append(("休む", rest[0], rest[1] + 30))
    # 同屏可能有多张授课卡。
    for left, right in ((0, 240), (240, 460), (460, 720)):
        study = locate(band, "InProduce.ButtonIconStudyDanceHif", (left, 78, right, 212), 0.90)
        if study:
            hits.append(("授業", study[0] + 27, study[1] + 83))
    return hits


def _coverage(image, rect, low, high):
    """归一化画面内的色块覆盖率。只看控件结构，不读取或生成点击动作。"""
    import cv2

    x, y, w, h = rect
    tile = image[y : y + h, x : x + w]
    if tile.shape[:2] != (h, w):
        return 0.0
    return cv2.inRange(cv2.cvtColor(tile, cv2.COLOR_BGR2HSV), low, high).mean() / 255.0


def _light(image, rect):
    return _coverage(image, rect, (0, 0, 232), (179, 36, 255)) > 0.68


def _warm(image, rect):
    return _coverage(image, rect, (3, 105, 160), (29, 255, 255)) > 0.64


def _drink_panel(image):
    # 这里只判断单按钮和弹窗。还须通过下方勾选框数量、间距、滚动条和饮料图块验证。
    return (
        _warm(image, (233, 1121, 257, 81))
        and _light(image, (34, 1095, 160, 53))
        and _light(image, (522, 1095, 160, 53))
    )


def _guidance_panel(image):
    # 教师标记 + 两侧白色面板 + 两种互斥的底栏。执行按钮必须由原流程独立验证。
    if image.shape[:2] != (1280, 720):
        return None

    def green(rect):
        return _coverage(image, rect, (60, 90, 100), (86, 255, 255))

    if not (0.16 < green((81, 73, 64, 56)) < 0.52 and _light(image, (33, 25, 150, 110))):
        return None
    if (
        _warm(image, (232, 1045, 256, 80))
        and _light(image, (570, 1048, 146, 70))
        and _coverage(image, (183, 1006, 354, 20), (0, 0, 70), (179, 92, 174)) > 0.46
    ):
        menu = (360, 469) if green((252, 457, 216, 24)) > 0.55 else None
        return (360, 1085), None, menu
    if (
        green((252, 759, 216, 24)) > 0.55
        and _light(image, (570, 941, 146, 70))
        and _light(image, (92, 1048, 245, 70))
        and _warm(image, (370, 1045, 255, 80))
    ):
        return None, (215, 1085), (360, 771)
    return None


def _audition_panel(image):
    # 三档试镜的色带、间距和白色外框，另由调用端验证两个票数门槛并排除日程页。
    for y, lo, hi in ((740, 0, 18), (857, 100, 130), (975, 52, 88)):
        if (
            _coverage(image, (73, y, 574, 90), (lo, 64, 115), (hi, 255, 255)) < 0.43
            or not _light(image, (57, y + 8, 10, 74))
            or not _light(image, (655, y + 8, 8, 74))
        ):
            return False
    return True


def drink_layout(image):
    """常规一新三旧或四旧：用勾选框间距定位分组，滚动及不完整列表保留原读取路径。"""
    if (
        image is None
        or image.shape != (1280, 720, 3)
        or not (_drink_panel(image) or locate(image, "keep_arrow", (222, 1100, 327, 1220)))
    ):
        return None
    from hiro.produce.drink_swap import checkboxes
    from hiro.vision.items import _scroll_complete

    checks = checkboxes(image)
    if len(checks) not in (4, 5) or not _scroll_complete(image):
        return None
    ys = [y for y, _ in checks]
    if not 194 <= ys[1] - ys[0] <= 245 or not all(118 <= b - a <= 145 for a, b in itertools.pairwise(ys[1:])):
        return None
    for y in ys:
        tile = image[y - 35 : y + 35, 70:138]
        if (tile[:, :, 0].astype(int) - tile[:, :, 2] > 20).mean() < 0.15:
            return None
    return checks


def visual_drinks(image):
    checks = drink_layout(image)
    if not checks or all(on for _, on in checks):
        return None
    from hiro import master
    from hiro.vision.items import OVERFLOW_MARGIN, OVERFLOW_MIN, _match_drink_icon

    drinks = []
    for y, _ in checks:
        score, second, asset = _match_drink_icon(image, 104, y)
        drink = master.drink_by_asset(asset) if score >= OVERFLOW_MIN and score - second >= OVERFLOW_MARGIN else None
        if not drink:
            return None
        drinks.append(
            {
                "index": max(0, len(drinks) - 1),
                "drink_id": drink.id,
                "name": drink.name,
                "y": y,
                "center": [104, y],
                "method": "icon",
                "score": round(score, 3),
                "margin": round(score - second, 3),
            }
        )
    return {
        "held": drinks[1:],
        "incoming": drinks[0],
        "incomings": drinks[:1],
        "complete": True,
        "select_left": len(checks) - 1 - sum(on for _, on in checks),
    }


def add_label(rows, text, x, y, width=84):
    if any(t == text and abs((b[1] + b[3]) // 2 - y) < 40 for t, _, b in rows):
        return
    rows.append((text, 0.90, (x - width // 2, y - 15, x + width // 2, y + 15)))


def guidance_boxes(image, rows):
    # 汉化版执行弹窗会遮住「特别指导」角标，先核对完整标题。
    confirm = any(
        key(text)
        in (
            "カスタマイズ実行確認",
            "特別指導実行確認",
            "定制执行确认",
            "自定义执行确认",
            "自定義執行確認",
            "自定義実行確認",
            "定制執行確認",
        )
        and b[0] < 350
        and b[1] < 1020
        for text, _, b in rows
    )
    if confirm:
        for i, (text, score, b) in enumerate(rows):
            x, y = (b[0] + b[2]) // 2, (b[1] + b[3]) // 2
            if 375 < x < 675 and 1110 < y < 1220 and key(text) in ("执行", "執行", "実行"):
                rows[i] = ("実行する", score, b)
            elif b[0] < 350 and y < 1020 and re.fullmatch(r"(定制|自定[义義])[执執実]行[确確][认認]", key(text)):
                rows[i] = ("カスタマイズ実行確認", score, b)
        return
    for i, (text, score, b) in enumerate(rows):
        y = (b[1] + b[3]) // 2
        if (
            920 <= y <= 1130
            and re.search(r"已(定制|自定[义義])", key(text))
            and (
                _guidance_panel(image)
                or locate(image, "sg_teacher", (45, 50, 175, 145), 0.80)
                or locate(image, "sg_menu", (265, 700, 455, 810), 0.80)
            )
        ):
            rows[i] = ("カスタマイズしました", score, b)
    if locate(image, "sg_exit_title", (32, 850, 365, 1000), 0.84):
        add_label(rows, "特別指導終了確認", 184, 938)
        if locate(image, "sg_exit_end", (450, 1110, 600, 1210), 0.85):
            add_label(rows, "終了する", 523, 1160)
        return
    # 特别指导：卡片详情也会显示菜单，只有下方的菜单配合返回按钮才是执行页。
    layout = _guidance_panel(image)
    if layout:
        grid, back, menu = layout
    else:
        if not locate(image, "sg_teacher", (45, 50, 175, 145), 0.80):
            return
        grid = locate(image, "sg_custom", (270, 1040, 485, 1125), 0.78)
        back = locate(image, "sg_back", (140, 1040, 345, 1125), 0.80)
        menu = locate(image, "sg_menu", (265, 435, 455, 810), 0.80)
    if not (grid or back or menu):
        return
    add_label(rows, "特別指導", 112, 49)
    if menu:
        add_label(rows, "カスタマイズメニュー", *menu)
    if grid:
        add_label(rows, "カスタマイズ", *grid)
        if layout or locate(image, "sg_remaining", (210, 980, 490, 1048), 0.78):
            add_label(rows, "カスタマイズ可能スキルカード", 328, 1017)
    if back and menu and menu[1] > 700:
        add_label(rows, "一覧に戻る", *back)
    for i, (text, score, box) in enumerate(rows):
        x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        t = key(text)
        label = None
        if grid and 345 < y < 420 and re.search("自定[义義]的技能卡", t):
            label = "カスタマイズするスキルカード"
        elif grid and 985 < y < 1045 and (m := re.search(r"自定[义義]技能卡[还還]有(\d+)[张張]", t)):
            label = f"カスタマイズ可能スキルカードあと{m[1]}枚"
        elif menu and 785 <= y <= 812 and (m := re.fullmatch(r"剩[余餘](\d+)次", t)):
            label = f"あと{m[1]}回"
        elif menu and 1040 < y < 1125 and x < 345 and t in ("返回概览", "返回概覧", "返回概覽", "返回一览", "返回一覧"):
            label = "一覧に戻る"
        elif back and 990 < y < 1050 and (m := re.fullmatch(r"累[计計]剩[余餘](\d+)次", t)):
            label = f"合計あと{m[1]}回"
        elif x > 580 and 940 < y < 1120 and t.endswith(("结束", "結束")):
            label = "終了"
        elif menu and 30 < y - menu[1] < 90:
            label = {"花費值-": "コスト-", "花费值-": "コスト-", "消耗体力减少追加": "消費体力減少追加"}.get(t)
        if label:
            rows[i] = (label, score, box)


def visual_boxes(image, rows):
    if image is None or getattr(image, "ndim", 0) != 3 or image.shape[2] != 3:
        return rows
    # 在补充任何视觉标签之前，只从 OCR 输入学习，避免模板自我强化。
    try:
        _learn(image, rows)
    except OSError:
        _log.debug("Localify 学习目录读写失败，继续识别")
    if image.shape[:2] == (280, 720):
        labels = {"営業", "おでかけ", "相談", "差し入れ", "授業", "特別指導", "活動支給", "休む"}
        for label, x, y in action_icons(image):
            if not any(
                (t in labels or "レッスン" in t or "授業" in t) and abs((b[0] + b[2]) // 2 - x) < 70 for t, _, b in rows
            ):
                add_label(rows, label, x, y)
        return rows
    if image.shape[:2] != (1280, 720):
        return rows
    checks = drink_layout(image)
    if checks:
        y = checks[0][0]
        add_label(rows, "受け取ったドリンク", 135, y - 100)
        add_label(rows, "手持ちのドリンク", 135, y + 109)
        add_label(rows, "残す", 380, 1159)
        add_label(rows, "Pドリンク所持上限", 165, 218)
        if not any("あと" in t and "選択" in t for t, _, _ in rows):
            left = len(checks) - 1 - sum(on for _, on in checks)
            if left >= 0:
                add_label(rows, f"あと{left}個選択", 360, 1209)
        _log.debug("Localify 饮料弹窗通过布局验证，勾选框数 %d", len(checks))
        return rows
    if rows:
        _anchored_dialog(image, rows)
        _anchored_result(image, rows)
    if locate(image, "support_cn_title", (24, 310, 285, 430), 0.83) and locate(
        image, "support_cn_cancel", (155, 1110, 312, 1210), 0.80
    ):
        add_label(rows, "ソート・フィルタ", 130, 366)
        add_label(rows, "キャンセル", 240, 1160)
        if locate(image, "support_cn_tab", (440, 990, 605, 1060), 0.80):
            add_label(rows, "フィルタ", 514, 1030)
        if locate(image, "support_cn_ok", (445, 1110, 608, 1210), 0.84):
            add_label(rows, "決定", 523, 1160)
    # 仅展示页：同时要求底部继续和对应标题，保留原生 tap_next 的二次验证。
    tap = locate(image, "result_continue_cn", (210, 1080, 510, 1210), 0.87)
    if (
        tap
        and (
            locate(image, "final_rating_cn", (120, 105, 600, 280), 0.86)
            or (
                locate(image, "audition_outcome_cn", (80, 575, 310, 795), 0.86)
                and locate(image, "audition_failed_cn", (255, 575, 565, 795), 0.86)
            )
        )
        and not any("TAPで次へ" in key(t) and box[1] > 1000 for t, _, box in rows)
    ):
        add_label(rows, "TAPで次へ", *tap)
    if any(key(t) == "AP不足" for t, _, _ in rows):
        for i, (text, score, box) in enumerate(rows):
            t = key(text).translate(OCR_GLYPHS)
            label = None
            if "宝石" in t or "钻石" in t:
                label = "ジュエル" + t
            elif m := re.fullmatch(r"AP缺少([0-9]{1,3})", t):
                label = f"APが{m[1]}不足しています"
            elif re.fullmatch(r"消耗AP饮料,?回[复復]AP[吗嗎]\??", t):
                label = "APドリンクを消費して、APを回復しますか？"
            elif t in ("回复", "恢复") and box[0] > 360 and box[1] > 1050:
                label = "回復する"
            if label:
                rows[i] = (label, score, box)
    if (
        any("獲得量" in t or "获得量" in t for t, _, _ in rows)
        and any("使" in t and 505 < b[0] < 600 and 920 < b[1] < 1030 for t, _, b in rows)
        and any("使" in t and 610 < b[0] < 690 and 920 < b[1] < 1030 for t, _, b in rows)
        and (
            _has(rows, (330, 860, 510, 992), ".*(道具|アイテム)", 0.70)
            or locate(image, "boost_items_cn", (330, 860, 510, 992), 0.78)
        )
    ):
        for i, (text, score, rect) in enumerate(rows):
            if "获得量" in text and 835 < rect[1] < 995:
                rows[i] = (text.replace("获得量", "獲得量"), score, rect)
        add_label(rows, "アイテム", 421, 926)
    nia_boxes(image, rows)
    guidance_boxes(image, rows)
    if locate(image, "diary", (560, 585, 712, 740)):
        return rows
    if not orange_button(image):
        return rows
    if not locate(image, "cross", (80, 1100, 180, 1220)) or not locate(image, "tick", (370, 1100, 466, 1220)):
        return rows
    # 标题相同的卡片跳过、再挑战等确认不能共用剧情规则。
    if any(re.search("再挑|消耗|消費|ジュエル|宝石|钻石|購入|购买|AP不足", key(t)) for t, _, _ in rows):
        return rows
    if locate(image, "story", (32, 965, 235, 1100), 0.79) and locate(image, "story_title", (30, 883, 235, 996), 0.80):
        add_label(rows, "スキップ確認", 119, 937)
        add_label(rows, "キャンセル", 240, 1159)
        add_label(rows, "決定", 523, 1159)
    elif locate(image, "stamina", (32, 965, 425, 1100)):
        add_label(rows, "体力已满,回复效果不会生效。", 216, 1018)
        add_label(rows, "キャンセル", 240, 1159)
        add_label(rows, "選択する", 523, 1159)
    elif locate(image, "network", (32, 997, 310, 1105)):
        add_label(rows, "通信エラー", 128, 973)
        add_label(rows, "リトライ", 523, 1159)
    return rows


def _passed(labels):
    # 「不」和「合格」可能是两个独立框，负面证据优先。
    heading = [(key(t), score) for t, score, x, y in labels if x < 235 and 95 < y < 220]
    return any(t == "合格" and score >= 0.85 for t, score in heading) and not any(
        "不" in t or "敗退" in t or "败退" in t for t, _ in heading
    )


def _tiers(rows):
    # 同一行的重复 OCR 框不算两档。
    return len(
        {
            i
            for t, score, b in rows
            if score >= 0.75 and 245 < (b[0] + b[2]) // 2 < 475 and re.search(r"\d以上", key(t))
            for i, y in enumerate((820, 938))
            if abs((b[1] + b[3]) // 2 - y) < 44
        }
    )


def nia_boxes(image, rows):
    # 试镜结果：底部中文按钮偶尔被拆成「下一」「步」。
    if _passed((t, score, (b[0] + b[2]) // 2, (b[1] + b[3]) // 2) for t, score, b in rows) and any(
        "再挑戦" in t and b[0] < 210 and b[1] > 1050 for t, _, b in rows
    ):
        parts = sorted(
            (b[0], key(t)) for t, _, b in rows if 315 < (b[0] + b[2]) // 2 < 460 and 1095 < (b[1] + b[3]) // 2 < 1175
        )
        if ("".join(t for _, t in parts) in ("下一步", "下一歩") and _warm(image, (240, 1098, 240, 68))) or (
            not any(t == "次へ" for _, t in parts) and locate(image, "nia_rank_next_cn", (295, 1080, 469, 1190), 0.88)
        ):
            add_label(rows, "次へ", 380, 1132)
    schedule = any(key(t) in ("スケジュール", "日程") and b[1] > 1060 for t, _, b in rows)
    tiers = _tiers(rows)
    prompt = "オーディションを選択してください"
    anchored = not schedule and tiers >= 2 and _audition_panel(image)
    if anchored:
        _log.debug("Localify 试镜三档色带及两行门槛已验证")
    if anchored or (not schedule and tiers >= 2 and locate(image, "nia_select_cn", (270, 540, 450, 660), 0.82)):
        add_label(rows, prompt, 360, 597)
    for i, (text, score, b) in enumerate(rows):
        t = key(text).translate(str.maketrans("選択試鏡無條終獎勵薦數開始", "选择试镜无条终奖励荐数开始"))
        y = (b[1] + b[3]) // 2
        # RapidOCR 将「试镜」读成「式鏡」，仅在日程表的活动栏内纠正。
        if schedule and 280 < y < 1050 and 270 < (b[0] + b[2]) // 2 < 650:
            t = t.replace("式镜", "试镜")
        stage = re.fullmatch(r"(1次|2次|最终)试镜", t)
        label = None
        if stage:
            prefix = stage[1].replace("最终", "最終")
            # 日程读取器用「中間」标识 mid1，第二场不可复用该标识。
            if schedule and y > 280:
                label = {"1次": "中間試験", "2次": "2次試験", "最終": "最終試験"}[prefix]
            else:
                label = prefix + "オーディション"
        elif not schedule:
            if t == "选择试镜" and 380 < y < 760:
                label = prompt
            elif (
                anchored and t in ("无糸件", "无系件") and 1030 <= y <= 1080 and 300 <= (b[0] + b[2]) // 2 <= 450
            ) or (t == "无条件" and y > 700 and 245 < (b[0] + b[2]) // 2 < 475 and tiers):
                label = "条件なし"
            elif t in ("试镜开始", "开始试镜") and y > 460:
                label = "オーディション開始"
            elif t in ("试镜奖励", "试镜加成") and y < 320:
                label = "オーディションボーナス"
            elif t in ("推荐投票数等级", "推荐票数等级"):
                label = "推奨投票数ランク"
        if label:
            rows[i] = (label, score, b)


def visual_template(frame, name):
    if getattr(frame, "img", None) is None or frame.img.shape != (1280, 720, 3):
        return None
    if name == "Produce.LogoNia" and frame.img is not None:
        from hiro.vision.ocr import Box, Text

        if (
            locate(frame.img, "nia_scenario_word", (130, 350, 590, 500), 0.85)
            and locate(frame.img, "nia_scenario_pro", (120, 780, 355, 1030), 0.82)
        ) or (
            _has(frame.boxes, (120, 780, 355, 1030), "(プロ)?PRO|プロ", 0.8)
            and _has(frame.boxes, (130, 350, 590, 500), "NEX?TIDOLAUDITION|N[.・]I[.・]A[.]?", 0.65)
        ):
            return Text("NIA", Box(200, 410, 525, 455), 0.90)
        return None
    if name == "Common.ButtonNext" and frame.img is not None:
        pos = locate(frame.img, "nia_rank_next_cn", (295, 1080, 469, 1190), 0.88)
        if (
            not pos
            and _warm(frame.img, (240, 1098, 240, 68))
            and _has(frame.boxes, (295, 1080, 469, 1190), "次へ|下一[步歩]")
        ):
            pos = (380, 1132)
        if (
            pos
            and _passed((t.text, t.conf, t.rect.center.x, t.rect.center.y) for t in frame.texts)
            and sum(
                t.text.lower() in {"1st", "2nd", "3rd", "4th", "5th", "6th"} and t.rect.center.x < 185
                for t in frame.texts
            )
            >= 2
        ):
            from hiro.vision.ocr import Box, Text

            x, y = pos
            return Text("次へ", Box(x - 44, y - 20, x + 44, y + 20), 0.92)
    if name == "InProduce.TextExamRankLargeFirst":
        from hiro.vision.ocr import Box, Text

        img = frame.img
        if (
            locate(img, "nia_skip", (596, 719, 720, 868), 0.84)
            and locate(img, "nia_first", (185, 0, 340, 80), 0.78)
            and locate(img, "nia_turns", (0, 0, 159, 66), 0.73)
        ) or _rank_first(img):
            return Text("1st", Box(224, 3, 292, 46), 0.9)
        return None
    if name in {"InProduce.TextPDiary", "InProduce.TextReviewCriteria", "InProduce.TextPDrinkMax"}:
        from hiro.vision.ocr import Box, Text

        if frame.img is None or frame.img.shape[:2] != (1280, 720):
            return None
        if name == "InProduce.TextPDrinkMax":
            if drink_layout(frame.img):
                return Text("Pドリンク所持上限", Box(60, 190, 276, 233), 0.9)
        elif (locate(frame.img, "diary", (560, 585, 712, 740)) and action_icons(frame.img[840:1120])) or (
            name == "InProduce.TextPDiary" and _diary_shape(frame)
        ):
            return Text("P手帳", Box(590, 645, 688, 710), 0.9)
    if name == "Common.ButtonClose" and frame.img is not None:
        if (
            _light(frame.img, (245, 1130, 225, 60))
            and not _pair(frame.img)
            and _has(frame.boxes, (35, 365, 240, 813), "领取完成|領取完成|額取完成|受取完了|受け取り完了")
            and (
                _has(frame.boxes, (295, 1110, 455, 1210), "关闭|關閉|閉じる")
                or (
                    _has(frame.boxes, (222, 1110, 310, 1210), "×|X")
                    and _has(frame.boxes, (295, 1110, 455, 1210), "美", 0.85)
                    and _has(frame.boxes, (180, 460, 550, 940), ".*以下[礼禮]物。?")
                )
            )
        ):
            from hiro.vision.ocr import Box, Text

            return Text("閉じる", Box(325, 1140, 400, 1180), 0.9)
        close = locate(frame.img, "close", (225, 1070, 316, 1210))
        if close and locate(frame.img, "completed", (35, 365, 240, 813)):
            from hiro.vision.ocr import Box, Text

            y = close[1]
            return Text("閉じる", Box(325, y - 20, 400, y + 20), 0.9)
