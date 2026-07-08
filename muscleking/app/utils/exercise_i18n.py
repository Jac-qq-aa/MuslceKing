"""Exercise name Chinese display and alias helpers."""
from __future__ import annotations

import re
from typing import Any, Iterable, List


PHRASE_ZH = {
    "3/4 sit-up": "四分之三仰卧起坐",
    "air bike": "空中蹬车",
    "good morning": "早安式",
    "muscle up": "双力臂",
    "pull up": "引体向上",
    "push up": "俯卧撑",
    "sit up": "仰卧起坐",
    "step up": "台阶上步",
    "chin up": "反握引体向上",
    "lat pulldown": "背阔肌下拉",
    "bench press": "卧推",
    "chest press": "胸推",
    "shoulder press": "肩推",
    "military press": "军式推举",
    "overhead press": "过顶推举",
    "leg press": "腿举",
    "calf raise": "提踵",
    "lateral raise": "侧平举",
    "front raise": "前平举",
    "rear delt": "后三角肌",
    "reverse fly": "反向飞鸟",
    "dumbbell fly": "哑铃飞鸟",
    "dumbbell incline fly": "上斜哑铃飞鸟",
    "cable standing fly": "站姿绳索飞鸟",
    "cable middle fly": "绳索中位飞鸟",
    "cable low fly": "低位绳索飞鸟",
    "cable incline fly": "上斜绳索飞鸟",
    "band reverse fly": "弹力带反向飞鸟",
    "squat to overhead reach": "深蹲上举伸展",
    "band squat": "弹力带深蹲",
    "barbell zercher squat": "泽奇杠铃深蹲",
    "deadlift": "硬拉",
    "romanian deadlift": "罗马尼亚硬拉",
    "stiff leg deadlift": "直腿硬拉",
    "hip thrust": "臀推",
    "glute bridge": "臀桥",
    "russian twist": "俄罗斯转体",
    "hammer curl": "锤式弯举",
    "preacher curl": "牧师凳弯举",
    "concentration curl": "集中弯举",
    "triceps extension": "肱三头肌伸展",
    "triceps pushdown": "肱三头肌下压",
    "skull crusher": "仰卧臂屈伸",
    "upright row": "直立划船",
    "bent over row": "俯身划船",
    "seated row": "坐姿划船",
    "inverted row": "反向划船",
    "face pull": "面拉",
}


WORD_ZH = {
    "ab": "腹肌",
    "abs": "腹肌",
    "abductors": "髋外展肌",
    "adduction": "内收",
    "adductors": "髋内收肌",
    "against": "对抗",
    "air": "空中",
    "alternate": "交替",
    "alternating": "交替",
    "arm": "臂",
    "arms": "双臂",
    "assisted": "辅助",
    "back": "背部",
    "ball": "球",
    "band": "弹力带",
    "bar": "杆",
    "barbell": "杠铃",
    "behind": "身后",
    "bench": "卧推凳",
    "bend": "弯曲",
    "bent": "俯身",
    "bicep": "肱二头肌",
    "biceps": "肱二头肌",
    "bike": "蹬车",
    "blaster": "训练器",
    "body": "身体",
    "bodyweight": "自重",
    "bosu": "波速球",
    "bridge": "桥式",
    "butterfly": "蝴蝶式",
    "cable": "绳索",
    "calf": "小腿",
    "calves": "小腿",
    "cardio": "有氧",
    "chest": "胸部",
    "chin": "下巴",
    "clean": "翻站",
    "close": "窄距",
    "concentration": "集中",
    "cross": "交叉",
    "crunch": "卷腹",
    "curl": "弯举",
    "curls": "弯举",
    "decline": "下斜",
    "delt": "三角肌",
    "delts": "三角肌",
    "dip": "臂屈伸",
    "dips": "臂屈伸",
    "donkey": "俯身",
    "double": "双",
    "down": "下",
    "dumbbell": "哑铃",
    "elbow": "肘",
    "exercise": "健身",
    "extension": "伸展",
    "female": "女性",
    "flexor": "屈肌",
    "floor": "地面",
    "fly": "飞鸟",
    "flyes": "飞鸟",
    "forearms": "前臂",
    "forward": "向前",
    "front": "前",
    "full": "完整",
    "glute": "臀肌",
    "glutes": "臀肌",
    "grip": "握距",
    "hack": "哈克",
    "hammer": "锤式",
    "hamstring": "腘绳肌",
    "hamstrings": "腘绳肌",
    "hand": "手",
    "hands": "双手",
    "hanging": "悬垂",
    "head": "头",
    "high": "高位",
    "hip": "髋",
    "incline": "上斜",
    "inner": "内侧",
    "inverse": "反向",
    "inverted": "倒置",
    "jump": "跳跃",
    "kettlebell": "壶铃",
    "kick": "踢腿",
    "kickback": "后踢",
    "knee": "膝",
    "kneeling": "跪姿",
    "knees": "双膝",
    "lat": "背阔肌",
    "lateral": "侧向",
    "leg": "腿",
    "legs": "双腿",
    "lever": "器械",
    "lift": "提拉",
    "low": "低位",
    "lower": "下背",
    "lunge": "弓步",
    "lying": "仰卧",
    "machine": "器械",
    "male": "男性",
    "medicine": "药球",
    "military": "军式",
    "morning": "早安",
    "muscle": "肌肉",
    "narrow": "窄距",
    "neck": "颈部",
    "neutral": "中立",
    "one": "单",
    "over": "过",
    "overhead": "过顶",
    "palm": "掌心",
    "palms": "掌心",
    "parallel": "平行",
    "pectorals": "胸肌",
    "plank": "平板支撑",
    "planche": "俄挺",
    "pov": "视角",
    "preacher": "牧师凳",
    "press": "推举",
    "prone": "俯卧",
    "pulldown": "下拉",
    "pullover": "上拉",
    "pull": "拉",
    "push": "推",
    "pushdown": "下压",
    "quads": "股四头肌",
    "raise": "上举",
    "rear": "后束",
    "resistance": "阻力",
    "revers": "反向",
    "reverse": "反向",
    "roll": "滚动",
    "roller": "滚轮",
    "rollerout": "滚轮伸展",
    "rope": "绳索",
    "rotation": "旋转",
    "row": "划船",
    "run": "跑",
    "russian": "俄罗斯",
    "seated": "坐姿",
    "serratus": "前锯肌",
    "shoulder": "肩部",
    "shrug": "耸肩",
    "side": "侧向",
    "single": "单侧",
    "sit": "坐",
    "sled": "雪橇",
    "smith": "史密斯机",
    "snatch": "抓举",
    "spider": "蜘蛛",
    "spine": "脊柱",
    "split": "分腿",
    "squat": "深蹲",
    "stability": "稳定",
    "stance": "站距",
    "standing": "站姿",
    "step": "台阶",
    "stiff": "直腿",
    "straight": "直臂",
    "stretch": "拉伸",
    "sumo": "相扑",
    "supine": "仰卧",
    "support": "支撑",
    "suspended": "悬挂",
    "tap": "触碰",
    "the": "",
    "through": "穿越",
    "throw": "投掷",
    "to": "至",
    "toe": "脚尖",
    "touch": "触碰",
    "towel": "毛巾",
    "tricep": "肱三头肌",
    "triceps": "肱三头肌",
    "twist": "转体",
    "twisted": "扭转",
    "twisting": "扭转",
    "two": "双",
    "up": "上",
    "upright": "直立",
    "v": "V字",
    "vertical": "垂直",
    "wall": "靠墙",
    "weighted": "负重",
    "wheel": "轮",
    "wide": "宽距",
    "with": "带",
    "wrist": "手腕",
    "zottman": "佐特曼",
}

WORD_ZH.update({
    "all": "四点",
    "ankle": "踝关节",
    "apart": "分开",
    "archer": "弓箭手式",
    "astride": "跨步",
    "backward": "向后",
    "balance": "平衡",
    "basic": "基础",
    "battling": "战绳",
    "bear": "熊爬",
    "bicycle": "自行车式",
    "board": "板",
    "bottoms": "壶铃底朝上",
    "box": "跳箱",
    "bradford": "布拉德福德",
    "burpee": "波比跳",
    "butt": "臀部",
    "circle": "绕环",
    "circles": "绕环",
    "circular": "环绕",
    "climber": "登山者",
    "crossover": "交叉",
    "crawl": "爬行",
    "drag": "拖拉",
    "elevated": "抬高",
    "fixed": "固定",
    "fours": "四点支撑",
    "forth": "向前向后",
    "gluteus": "臀肌",
    "guillotine": "颈前",
    "heel": "脚跟",
    "heels": "脚跟",
    "horizontal": "水平",
    "hyght": "高位",
    "internal": "内旋",
    "jack": "折刀",
    "jefferson": "杰佛逊",
    "jm": "JM式",
    "judo": "柔道式",
    "knife": "刀式",
    "landmine": "地雷管",
    "major": "大肌",
    "motion": "活动范围",
    "mountain": "登山",
    "pallof": "帕洛夫",
    "pec": "胸肌",
    "pectoralis": "胸肌",
    "pendlay": "彭德雷",
    "pin": "安全杆",
    "piriformis": "梨状肌",
    "pose": "体式",
    "pro": "专业",
    "pulley": "滑轮",
    "rack": "架上",
    "range": "幅度",
    "rectus": "股直肌",
    "rocking": "摇摆",
    "rocky": "洛基式",
    "ropes": "绳索",
    "skier": "滑雪式",
    "skull": "头后",
    "skullcrusher": "仰卧臂屈伸",
    "squad": "四点支撑",
    "squatting": "深蹲姿",
    "stirrups": "把手",
    "sz": "SZ杆",
    "thruster": "推举深蹲",
    "touchers": "触碰",
    "underhand": "反握",
    "variation": "变化式",
    "yoga": "瑜伽",
})


TERM_ZH = {
    "body weight": "自重",
    "band": "弹力带",
    "barbell": "杠铃",
    "dumbbell": "哑铃",
    "kettlebell": "壶铃",
    "cable": "绳索器械",
    "machine": "器械",
    "abs": "腹肌",
    "abductors": "髋外展肌",
    "adductors": "髋内收肌",
    "biceps": "肱二头肌",
    "calves": "小腿肌群",
    "cardiovascular system": "心肺系统",
    "delts": "三角肌",
    "forearms": "前臂肌群",
    "glutes": "臀肌",
    "hamstrings": "腘绳肌",
    "hip flexors": "髋屈肌",
    "lats": "背阔肌",
    "levator scapulae": "肩胛提肌",
    "pectorals": "胸肌",
    "quads": "股四头肌",
    "serratus anterior": "前锯肌",
    "spine": "脊柱肌群",
    "traps": "斜方肌",
    "triceps": "肱三头肌",
    "upper back": "上背部",
    "lower back": "下背部",
}


STOP_WORDS = {"a", "an", "and", "for", "in", "of", "on", "the", "to", "with"}

QUERY_REPLACEMENTS = {
    "飞乌": "飞鸟",
    "飞岛": "飞鸟",
    "飞呜": "飞鸟",
    "卧堆": "卧推",
    "深吨": "深蹲",
    "伸蹲": "深蹲",
    "侧平局": "侧平举",
    "硬垃": "硬拉",
}

QUERY_STOP_WORDS = [
    "如何",
    "怎么",
    "怎样",
    "练习",
    "训练",
    "动作",
    "做",
    "练",
    "的",
    "？",
    "?",
]


def translate_exercise_name(name: str) -> str:
    """Return a Chinese display name for an English exercise name."""
    normalized = _normalize_name(name)
    if not normalized:
        return ""
    if normalized in PHRASE_ZH:
        return PHRASE_ZH[normalized]

    translated = normalized
    placeholders: dict[str, str] = {}
    for idx, (phrase, chinese) in enumerate(sorted(PHRASE_ZH.items(), key=lambda item: len(item[0]), reverse=True)):
        if phrase in translated:
            token = f"__P{idx}__"
            placeholders[token] = chinese
            translated = translated.replace(phrase, f" {token} ")

    parts: List[str] = []
    for token in re.findall(r"__P\d+__|[a-zA-Z]+|\d+/\d+|\d+|°|[()]", translated):
        if token in placeholders:
            parts.append(placeholders[token])
            continue
        lower = token.lower()
        if lower in STOP_WORDS:
            continue
        if lower in WORD_ZH:
            value = WORD_ZH[lower]
            if value:
                parts.append(value)
            continue
        if re.fullmatch(r"\d+/\d+|\d+|°", token):
            parts.append(token)
            continue
        if token == "(":
            parts.append("（")
        elif token == ")":
            parts.append("）")
        else:
            parts.append(_fallback_unknown_word(lower))

    result = "".join(parts)
    result = result.replace("单臂臂", "单臂").replace("双臂臂", "双臂")
    result = result.replace("单腿腿", "单腿").replace("双腿腿", "双腿")
    return result or name


def build_exercise_aliases(name: str, name_zh: str = "") -> List[str]:
    aliases = [name, name_zh or translate_exercise_name(name)]
    lowered = name.lower()
    if "squat" in lowered:
        aliases.append("深蹲")
    if "fly" in lowered and "butterfly" not in lowered:
        aliases.extend(["飞鸟", "夹胸"])
    if "deadlift" in lowered:
        aliases.append("硬拉")
    if "curl" in lowered:
        aliases.append("弯举")
    if "press" in lowered:
        aliases.append("推举")
    if "row" in lowered:
        aliases.append("划船")
    return _dedupe(aliases)


def normalize_exercise_query(query: str) -> str:
    text = str(query or "").strip()
    for wrong, right in QUERY_REPLACEMENTS.items():
        text = text.replace(wrong, right)
    return text


def compact_exercise_query(query: str) -> str:
    text = normalize_exercise_query(query)
    for word in QUERY_STOP_WORDS:
        text = text.replace(word, "")
    return re.sub(r"\s+", "", text)


def translate_terms(value: Any) -> Any:
    if isinstance(value, list):
        return [translate_terms(item) for item in value]
    text = str(value).strip()
    if not text:
        return value
    return TERM_ZH.get(text.lower(), text)


def _normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name or "").strip().lower())


def _fallback_unknown_word(word: str) -> str:
    if not word:
        return ""
    return ""


def _dedupe(values: Iterable[str]) -> List[str]:
    seen: dict[str, None] = {}
    for value in values:
        cleaned = str(value).strip()
        if cleaned:
            seen.setdefault(cleaned, None)
    return list(seen.keys())
