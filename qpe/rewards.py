"""MetricReasoner-inspired format/exponential/binned reward.

Absolute-error bands are reported in the paper; exact coefficients and
normalization have not been verified. These are explicit adaptation defaults.
"""
import math
from qpe.prompts import number


def reward_parts(completion,truth,relative=False):
    if isinstance(completion,list):
        completion=''.join(x.get('content','') for x in completion)
    pred=number(completion)
    if pred is None:
        return 0.,0.,0.
    err=abs(pred-float(truth))
    if relative:
        err/=max(abs(float(truth)),1e-8)
    fmt=1. if '<answer>' in completion and '</answer>' in completion else 0.
    ep=math.exp(-err)
    bp=1. if err<.25 else .5 if err<.5 else .25 if err<1 else 0.
    return fmt,ep,bp


def metric_reward(completions,answer,**kwargs):
    return [sum(reward_parts(c,y)) for c,y in zip(completions,answer)]


def relative_reward(completions,answer,**kwargs):
    return [sum(reward_parts(c,y,True)) for c,y in zip(completions,answer)]
