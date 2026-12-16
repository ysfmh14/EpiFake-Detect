"""All labeling functions (LLM, PLM, rules, claims, NLI)."""
import re

import numpy as np
from snorkel.labeling import labeling_function, LabelingFunction

from . import config as cfg
from .config import TRUE, FAKE, ABSTAIN
from .cache import cache, md5, text_id
from .prompts import PROMPTS, has_title
from .llm import clickbait_id
from .plm import plm_probs
from .sources import (CREDIBLE_SOURCES, SUSPICIOUS_SOURCES, source_host,
                      host_matches)


# ---------- LLM LFs (read the cache) ----------

def llm_vote(text, pk):
    """Majority vote of the LLMs from the cache -> (answer, confidence)."""
    tid = text_id(text)
    if tid is None:
        return None, 0.0
    answers = [cache.get(f"{m}|{pk}|{tid}") for m in cfg.LLM_MODELS]
    valid = [a for a in answers if a in ("YES", "NO")]
    if len(valid) < 2:
        return None, 0.0
    yes, no = valid.count("YES"), valid.count("NO")
    if yes > no:
        return "YES", yes / len(cfg.LLM_MODELS)
    if no > yes:
        return "NO", no / len(cfg.LLM_MODELS)
    return None, 0.0


def make_llm_lf(pk, spec):
    yes_label, no_label = spec["yes"], spec["no"]
    unanimous = spec.get("unanimous", False)

    def f(x):
        answer, conf = llm_vote(getattr(x, cfg.TEXT_COLUMN, None), pk)
        if answer is None:
            return ABSTAIN
        if unanimous and conf < 1.0:
            return ABSTAIN
        return yes_label if answer == "YES" else no_label
    return LabelingFunction(name=f"lf_{pk}", f=f)


@labeling_function()
def lf_title_clickbait(x):
    """FAKE if at least 2 of 3 LLMs judge the title clickbait, otherwise ABSTAIN."""
    text = getattr(x, cfg.TEXT_COLUMN, None)
    title = getattr(x, cfg.TITLE_COLUMN, None)
    if text_id(text) is None or not has_title(title):
        return ABSTAIN
    cid = clickbait_id(title, text)
    answers = [cache.get(f"{m}|clickbait|{cid}") for m in cfg.LLM_MODELS]
    return FAKE if answers.count("YES") >= 2 else ABSTAIN


# ---------- PLM LFs ----------

def make_plm_lf(name):
    def f(x):
        res = plm_probs(name, getattr(x, cfg.TEXT_COLUMN, None))
        if res is None:
            return ABSTAIN
        p_true, p_fake = res
        if p_fake >= cfg.PLM_THRESHOLD:
            return FAKE
        if p_true >= cfg.PLM_THRESHOLD:
            return TRUE
        return ABSTAIN
    return LabelingFunction(name=f"lf_{name.lower()}", f=f)


# ---------- Claim / NLI LFs ----------

def aggregate_claim_verdicts(verdicts):
    verified = [v for v in verdicts if v in (TRUE, FAKE)]
    n_fake = verified.count(FAKE)
    if n_fake >= cfg.MIN_FAKE_CLAIMS:
        return FAKE
    if len(verified) >= 2 and n_fake == 0:
        return TRUE
    return ABSTAIN


@labeling_function()
def lf_claim_level(x):
    tid = text_id(getattr(x, cfg.TEXT_COLUMN, None))
    if tid is None:
        return ABSTAIN
    claims = cache.get(f"{cfg.CLAIM_MODEL}|claims|{tid}") or []
    verdicts = [cache.get(f"{cfg.CLAIM_MODEL}|verify|{md5(c)}") for c in claims]
    return aggregate_claim_verdicts(verdicts)


@labeling_function()
def lf_nli_contradiction(x):
    tid = text_id(getattr(x, cfg.TEXT_COLUMN, None))
    if tid is None:
        return ABSTAIN
    return cache.get(f"nli|article|{tid}", ABSTAIN)


# ---------- Source LFs ----------

@labeling_function()
def lf_source_credibility(x):
    host = source_host(getattr(x, cfg.SOURCE_COLUMN, None))
    if not host:
        return ABSTAIN
    return TRUE if any(host_matches(host, d) for d in CREDIBLE_SOURCES) else ABSTAIN


@labeling_function()
def lf_suspicious_source(x):
    host = source_host(getattr(x, cfg.SOURCE_COLUMN, None))
    if not host:
        return ABSTAIN
    return FAKE if any(host_matches(host, d) for d in SUSPICIOUS_SOURCES) else ABSTAIN


# ---------- Rule-based LFs ----------

# Typical phrasings of texts that REPORT a dubious claim
# (highly predictive on this dataset: to be discussed as a bias in the paper)
FACTCHECK_PATTERNS = [
    r"\b(post|posts|video|photo|image|message|picture)s?\b.{0,80}\b(claim|claims|claiming|purportedly|allegedly|purports)\b",
    r"\bshared (on|across) (facebook|twitter|whatsapp|instagram|tiktok|social media)\b",
    r"\bviral (post|video|message|claim|photo)\b",
    r"\b(false|fake|bogus) (story|claim|news|rumou?r)\b",
    r"\bhoax\b", r"\bdebunk(ed|s)?\b", r"\bmisleading claim\b",
]

ATTRIBUTION_PATTERNS = [
    r"\baccording to\b", r"\breported by\b", r"\bconfirmed by\b",
    r"\bdata from\b", r"\bstudy published\b", r"\bpublished in\b",
    r"\bresearch(ers)? (at|from|published)\b", r"\bofficials?\b",
    r"\bsaid\b", r"\bsays\b", r"\bwoah\b", r"\bwahis\b", r"\bfao\b",
    r"\busda\b", r"\bveterinar(y|ian)s? (authorit|service|officer)",
    r"\bministry of agriculture\b", r"\bhealth authorities\b",
    r"\bjournal\b", r"\bdoi\b",
]


def _clean_text(x):
    text = getattr(x, cfg.TEXT_COLUMN, None)
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    return str(text).lower()


@labeling_function()
def lf_factcheck_phrasing(x):
    t = _clean_text(x)
    if t is None:
        return ABSTAIN
    return FAKE if any(re.search(p, t) for p in FACTCHECK_PATTERNS) else ABSTAIN


@labeling_function()
def lf_missing_attribution(x):
    t = _clean_text(x)
    if t is None or len(t.split()) < 100:
        return ABSTAIN
    n = sum(1 for p in ATTRIBUTION_PATTERNS if re.search(p, t))
    return FAKE if n == 0 else ABSTAIN


def build_lfs(has_source, has_title_col):
    lfs = []
    if has_source:
        lfs += [lf_source_credibility, lf_suspicious_source]
    for pk, spec in PROMPTS.items():
        if cfg.ENABLED_LLM_LFS is None or pk in cfg.ENABLED_LLM_LFS:
            lfs.append(make_llm_lf(pk, spec))
    if cfg.ENABLE_CLICKBAIT and has_title_col:
        lfs.append(lf_title_clickbait)
    lfs += [lf_missing_attribution, lf_factcheck_phrasing]
    lfs += [make_plm_lf(n) for n in cfg.PLM_MODELS]
    if cfg.ENABLE_CLAIMS:
        lfs.append(lf_claim_level)
    if cfg.ENABLE_NLI:
        lfs.append(lf_nli_contradiction)
    return lfs
