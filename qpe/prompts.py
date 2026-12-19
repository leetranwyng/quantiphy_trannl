import re
import math

SYSTEM = 'You solve quantitative physical reasoning from visual observations and one supplied physical prior. Use the prior to convert relative measurements into physical units. Follow the requested units. Never assume an unstated calibration. End with <answer>NUMBER</answer> (number only).'


def prompt(question, prior, times):
    return f'Physical prior: {prior}\nQuestion: {question}\nFrame times (seconds, in order): {times}\nIdentify the prior and target, estimate relative geometry and displacement/time as needed, reason about scale and perspective, then answer in the unit requested by the question.'


def number(text):
    matches = re.findall(r'<answer>\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*</answer>',text,re.I)
    if not matches:
        m = re.fullmatch(r'\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*',text)
        if not m:
            return None
        matches = [m.group(1)]
    v = float(matches[-1])
    return v if math.isfinite(v) else None
