"""DMM Localify 文字适配，保留原始 OCR 坐标和置信度。"""

import itertools
import json
import re
import unicodedata
from pathlib import Path

RULES = json.loads(Path(__file__).with_name("localify_rules.json").read_text(encoding="utf-8"))
FIELD = re.compile(r"\{([0-9]+)(?::[^{}]+)?\}")
NUMBER = r"[0-9]+(?:[,./:][0-9]+)*"
# 日文 OCR 会把简体汉化的字读成日文或繁体形。只在能唯一回查词表时采用。
OCR_GLYPHS = str.maketrans(
    {
        "時": "时",
        "間": "间",
        "獲": "获",
        "選": "选",
        "擇": "择",
        "確": "确",
        "認": "认",
        "設": "设",
        "結": "结",
        "継": "继",
        "續": "续",
        "訓": "训",
        "練": "练",
        "試": "试",
        "験": "验",
        "驗": "验",
        "級": "级",
        "線": "线",
        "戰": "战",
        "戦": "战",
        "評": "评",
        "価": "价",
        "價": "价",
        "領": "领",
        "報": "报",
        "勵": "励",
        "數": "数",
        "點": "点",
        "憶": "忆",
        "張": "张",
        "強": "强",
        "換": "换",
        "復": "复",
        "購": "购",
        "賣": "卖",
        "關": "关",
        "閉": "闭",
        "顕": "显",
        "顯": "显",
        "覽": "览",
        "後": "后",
        "開": "开",
        "動": "动",
        "寶": "宝",
        "鑽": "钻",
        "語": "语",
        "標": "标",
        "問": "问",
        "錯": "错",
        "諮": "咨",
        "詢": "询",
        "終": "终",
        "稱": "称",
        "調": "调",
        "編": "编",
        "進": "进",
        "兌": "兑",
        "導": "导",
        "補": "补",
        "擾": "扰",
        "輪": "轮",
        "現": "现",
        "製": "制",
        "執": "执",
        "賽": "赛",
        "請": "请",
        "過": "过",
        "離": "离",
        "滿": "满",
        "斂": "敛",
        "飲": "饮",
        "詳": "详",
        "禮": "礼",
        "對": "对",
        "縮": "缩",
    }
)


def _join_memory_timing(rows, rule, offset):
    """回忆详情的时机标签偶尔被 OCR 拆开，只拼接相邻且完整命中词典的片段。"""
    parts = sorted(
        (
            (b[0], i, key(t), score, b)
            for i, (t, score, b) in enumerate(rows)
            if inside(rule["region"], (b[0] + b[2]) // 2, (b[1] + b[3]) // 2 + offset)
        )
    )
    if not 2 <= len(parts) <= 4:
        return rows
    boxes = [p[4] for p in parts]
    if any(abs(a[1] + a[3] - b[1] - b[3]) > 20 or not -5 <= b[0] - a[2] <= 32 for a, b in itertools.pairwise(boxes)):
        return rows
    token = "".join(p[2] for p in parts)
    if token not in rule["terms"]:
        return rows
    rect = (boxes[0][0], min(b[1] for b in boxes), boxes[-1][2], max(b[3] for b in boxes))
    merged = (token, min(p[3] for p in parts), rect)
    indices = {p[1] for p in parts}
    first = min(indices)
    return [merged if i == first else row for i, row in enumerate(rows) if i == first or i not in indices]


def key(text):
    text = re.sub(r"<[^>]+>", "", text).replace("[__split__]", "").replace(r"\n", "")
    return "".join(unicodedata.normalize("NFKC", text).split())


FILTER_GLYPHS = {
    **OCR_GLYPHS,
    **str.maketrans(
        {
            "択": "择",
            "篩": "筛",
            "類": "类",
            "覺": "觉",
            "覚": "觉",
            "視": "视",
            "護": "护",
            "輔": "辅",
            "義": "义",
            "簽": "签",
            "籤": "签",
            "競": "竞",
            "場": "场",
            "長": "长",
            "減": "减",
            "沒": "没",
            "稱": "称",
            "廣": "广",
            "広": "广",
            "澤": "泽",
            "鈴": "铃",
            "倉": "仓",
            "姫": "姬",
            "氷": "冰",
        }
    ),
}
FILTER_CHECKMARKS = re.compile(r"^[✓✔√○●△▽□◇☐]+")


def filter_key(text):
    return FILTER_CHECKMARKS.sub("", key(text)).translate(FILTER_GLYPHS)


def inside(region, x, y):
    x1, y1, x2, y2 = region
    return x1 <= x <= x2 and y1 <= y <= y2


def numeric_pattern(text):
    parts = []
    fields = set()
    cursor = 0
    for match in FIELD.finditer(text):
        parts.append(re.escape(text[cursor : match.start()]))
        number = match[1]
        parts.append(f"(?P=f{number})" if number in fields else f"(?P<f{number}>{NUMBER})")
        fields.add(number)
        cursor = match.end()
    parts.append(re.escape(text[cursor:]))
    return re.compile("".join(parts))


def card_aliases(card_names):
    aliases = {}
    japanese = set()
    for kind in ("idols", "supports"):
        for card in card_names[kind].values():
            ja, zh = card["ja"], card["zh"]
            japanese.add(key(ja))
            if not zh:
                continue
            aliases.setdefault(key(zh), set()).add(key(ja))
            if character := card.get("character"):
                full_ja = key(f"【{ja}】{character['ja']}")
                japanese.add(full_ja)
                for name in {character["ja"], character["zh"]}:
                    full_zh = key(f"【{zh}】{name}")
                    aliases.setdefault(full_zh, set()).add(full_ja)
    return {
        source: next(iter(targets))
        for source, targets in aliases.items()
        if len(targets) == 1 and source not in japanese
    }


class Recognition:
    def __init__(self, settings, card_names):
        self.card_names = card_names
        self.terms = {**card_aliases(card_names), **settings["terms"], **RULES["aliases"]}
        by_spelling = {}
        for source, target in self.terms.items():
            by_spelling.setdefault(key(source).translate(OCR_GLYPHS), set()).add(target)
        self.ocr_terms = {k: next(iter(v)) for k, v in by_spelling.items() if len(v) == 1}
        filter_terms = {}
        for card in card_names["idols"].values():
            if character := card.get("character"):
                filter_terms[character["zh"]] = character["ja"]
        filter_terms.update(RULES["memory_filter_terms"])
        self.filter_terms = {filter_key(label): label for label in filter_terms.values()}
        self.filter_terms.update({filter_key(label): target for label, target in filter_terms.items()})
        self.patterns = {}
        self.markers = {
            name: (region, {key(label).translate(OCR_GLYPHS) for label in labels})
            for name, (region, labels) in RULES["markers"].items()
        }
        for source, target in {**settings.get("numeric", {}), **RULES.get("numeric", {})}.items():
            initial = "" if source.startswith("{") else source[0]
            self.patterns.setdefault(initial, []).append((numeric_pattern(source), target))

    def text(self, text):
        token = key(text)
        if token in self.terms:
            return self.terms[token]
        spelling = token.translate(OCR_GLYPHS)
        if spelling != token and spelling in self.ocr_terms:
            return self.ocr_terms[spelling]
        if token and any("0" <= c <= "9" for c in token):
            matches = set()
            for item in dict.fromkeys((token, spelling)):
                for pattern, target in (*self.patterns.get(item[0], ()), *self.patterns.get("", ())):
                    if match := pattern.fullmatch(item):
                        matches.add(FIELD.sub(lambda field: match[f"f{field[1]}"], target))
            if len(matches) == 1:
                return matches.pop()
        return text

    def boxes(self, rows):
        return [(self.text(text), confidence, rect) for text, confidence, rect in rows]

    def screen_boxes(self, translated, *, y_offset=0):
        scoped = []
        for rule in RULES.get("scoped_aliases", ()):
            if all(
                any(
                    self._matches(name, text, (x1 + x2) // 2, (y1 + y2) // 2 + y_offset)
                    for text, _, (x1, y1, x2, y2) in translated
                )
                for name in rule.get("requires", ())
            ):
                scoped.append(rule)
        for rule in scoped:
            if "memory_skill_title" in rule.get("requires", ()):
                translated = _join_memory_timing(translated, rule, y_offset)
        filter_open = any(
            self._matches("filter_title", text, (x1 + x2) // 2, (y1 + y2) // 2 + y_offset)
            for text, _, (x1, y1, x2, y2) in translated
        )
        result = []
        for text, confidence, rect in translated:
            x1, y1, x2, y2 = rect
            x, y = (x1 + x2) // 2, (y1 + y2) // 2 + y_offset
            if filter_open and inside(RULES["memory_filter_region"], x, y):
                text = self.filter_terms.get(filter_key(text), text)
            token = key(text)
            for rule in scoped:
                if token in rule["terms"] and inside(rule["region"], x, y):
                    text = rule["terms"][token]
                    break
            result.append((text, confidence, rect))
        return result

    def _matches(self, name, text, x, y):
        region, labels = self.markers[name]
        return inside(region, x, y) and key(text).translate(OCR_GLYPHS) in labels

    def marker(self, frame, name, *, y_min=0, y_max=1280):
        return next(
            (
                t
                for t in frame.texts
                if y_min <= t.rect.center.y <= y_max and self._matches(name, t.text, t.rect.center.x, t.rect.center.y)
            ),
            None,
        )

    def template(self, frame, name):
        from hiro.vision.localify_visual import visual_template

        if (visual := visual_template(frame, name)) is not None:
            return visual
        rule = RULES["templates"].get(name)
        if rule is None:
            return None
        for case in rule if isinstance(rule, list) else (rule,):
            if hit := self._template_case(frame, case):
                return hit
        return None

    def _template_case(self, frame, rule):
        if not all(self.marker(frame, marker) for marker in rule.get("requires", ())):
            return None
        hit = self.marker(frame, rule["marker"])
        if hit is not None and "rect" in rule:
            hit = hit._replace(rect=type(hit.rect)(*rule["rect"]))
        color = rule.get("color")
        if color is None and "orange" in rule:
            color = (rule["orange"], (5, 135, 200), (30, 255, 255))
        if hit is None or color is None:
            return hit
        import cv2

        (x1, y1, x2, y2), lower, upper = color
        if frame.img is None or frame.img.shape[0] < y2 or frame.img.shape[1] < x2:
            return None
        hsv = cv2.cvtColor(frame.img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, tuple(lower), tuple(upper))
        return hit if cv2.countNonZero(mask) > mask.size * 0.45 else None

    def has_template(self, name):
        return name in RULES["templates"] or name in (
            "Produce.LogoNia",
            "Common.ButtonNext",
            "InProduce.TextExamRankLargeFirst",
            "InProduce.TextPDrinkMax",
            "InProduce.TextPDiary",
            "Common.ButtonClose",
        )

    def point(self, name):
        return tuple(RULES["points"][name])

    def starts_with(self, text, name):
        return key(text).startswith(tuple(RULES.get("prefixes", {}).get(name, ())))

    def contains_term(self, text, name):
        return any(term in key(text) for term in RULES.get("terms_in_text", {}).get(name, ()))

    def menu_close(self, frame, ocr_boxes):
        if not all(self.marker(frame, name) for name in ("menu_profile", "menu_friend", "menu_card", "menu_club")):
            return None
        (left, top), labels = RULES["menu_close"]
        for text, _, (x1, y1, x2, y2) in ocr_boxes(frame.img[top:, left:]):
            if text.strip() in labels and x2 - x1 >= 25 and y2 - y1 >= 25:
                return left + (x1 + x2) // 2, top + (y1 + y2) // 2
        return None
