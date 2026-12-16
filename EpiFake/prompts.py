"""LLM prompts (animal epidemiology, "reported claim" logic).

yes / no = label returned when the vote answer is YES / NO.
"Flaw detector" LFs return FAKE if YES, otherwise ABSTAIN
(the absence of a flaw does not prove the article is true).
"""
import re

import numpy as np

from .config import DOMAIN, FAKE, TRUE, ABSTAIN

PROMPTS = {
    "reported_false_claim": dict(
        instruction=(
            f"Does this text contain or report a claim about {DOMAIN} that is "
            "false, misleading, unverified, or that has been debunked? "
            "If the text reports a rumor or a viral post in order to debunk it, "
            "answer YES, because the claim it reports is false."),
        yes=FAKE, no=TRUE),
    "scientific_rigor": dict(
        instruction=(
            f"Are the main claims of this text consistent with established "
            f"knowledge in {DOMAIN}?"),
        yes=TRUE, no=FAKE),
    "evidence": dict(
        instruction=(
            "Does the text support its main animal health or epidemiological "
            "claims with credible, verifiable evidence (scientific studies, "
            "official statistics, veterinary authorities, recognized experts)?"),
        yes=TRUE, no=FAKE),
    "emotional_language": dict(
        instruction=("Does the text use emotional, sensationalist, alarmist "
                     "or exaggerated language?"),
        yes=FAKE, no=TRUE),
    "terminology_errors": dict(
        instruction=(f"Does the text use veterinary or animal epidemiology "
                     f"terminology incorrectly (wrong disease, pathogen, host "
                     f"species or transmission route)?"),
        yes=FAKE, no=TRUE),
    "logical_incoherence": dict(
        instruction=("Does the text contain logical contradictions or "
                     "incoherent reasoning?"),
        yes=FAKE, no=TRUE),
    "numerical_inconsistency": dict(
        instruction=(
            "Does the text contain numbers (statistics, percentages, counts, "
            "rates, dates, quantities) that are internally inconsistent, "
            "implausible or misleading? Answer YES if you detect a problematic "
            "numerical claim, NO otherwise."),
        yes=FAKE, no=TRUE),
    "temporal_inconsistency": dict(
        instruction=(
            "Does the text contain temporal inconsistencies (impossible "
            "chronology, incompatible dates, or events that conflict with the "
            "known timeline of an outbreak)? Answer YES or NO."),
        yes=FAKE, no=TRUE),
    "entity_inconsistency": dict(
        instruction=(
            "Does the text contain inconsistencies or implausible associations "
            "involving named entities (diseases, pathogens, animal species, "
            "veterinary organizations, institutions, locations, countries)? "
            "Answer YES or NO."),
        yes=FAKE, no=TRUE),
    "overgeneralization": dict(
        instruction=(
            "Does the text make unsupported generalizations from limited "
            "evidence (a single farm or small study generalized to all animals "
            "or regions, an isolated case presented as a general fact, a "
            "preliminary finding presented as definitive)? Answer YES if a "
            "clear problematic generalization exists."),
        yes=FAKE, no=TRUE),
    "absolute_claims": dict(
        instruction=(
            "Does the text make absolute, categorical or unsupported claims "
            "(always, never, guaranteed, 100% effective, without any doubt)? "
            "Answer YES only if they are clearly unsupported."),
        yes=FAKE, no=TRUE),
    "anecdotal_evidence": dict(
        instruction=(
            "Does the text rely mainly on personal anecdotes or individual "
            "experiences (one animal, one farm, one testimony) instead of "
            "scientific or official evidence to support its main claims?"),
        yes=FAKE, no=TRUE),
    # --- Subtler LFs: unanimity of all LLMs required ---
    "causal_inference": dict(
        instruction=(
            f"Does the text present a correlation or temporal association as "
            f"proof that one event causes another in {DOMAIN} (for example "
            f"attributing the occurrence or spread of an animal disease to a "
            f"factor without sufficient evidence)?"),
        yes=FAKE, no=TRUE, unanimous=True),
    "study_interpretation": dict(
        instruction=(
            "Does the text overinterpret or misrepresent scientific studies "
            "(preliminary findings presented as definitive, laboratory or "
            "experimental-animal results presented as proven field effects or "
            "effects in other species or in humans, ignored limitations)?"),
        yes=FAKE, no=TRUE, unanimous=True),
    "false_consensus": dict(
        instruction=(
            "Does the text present an individual opinion, an isolated claim or "
            "a minority position as if it were established scientific "
            "consensus?"),
        yes=FAKE, no=TRUE, unanimous=True),
    "scientific_uncertainty": dict(
        instruction=(
            "Does the text present uncertain, preliminary or limited findings "
            "in animal health with excessive certainty, omitting important "
            "limitations or uncertainty?"),
        yes=FAKE, no=TRUE, unanimous=True),
}

CLICKBAIT_INSTRUCTION = (
    "Is the TITLE of this article clickbait? Clickbait means the title is "
    "sensationalist, exaggerated, alarmist, creates a curiosity gap "
    "(e.g. 'You won't believe...', 'Shocking...'), uses excessive capitals or "
    "punctuation, or promises or implies something that the article content "
    "does not actually support. A neutral, informative headline is NOT clickbait.")


def build_yes_no_prompt(article, instruction):
    return (f"Article:\n{article}\n\nTask:\n{instruction}\n\n"
            "Answer only YES or NO.")


def parse_yes_no(response):
    r = str(response).strip().upper()
    if re.search(r"\bYES\b", r):
        return "YES"
    if re.search(r"\bNO\b", r):
        return "NO"
    return None


def has_title(title):
    return (title is not None
            and not (isinstance(title, float) and np.isnan(title))
            and str(title).strip() != "")


def build_clickbait_prompt(title, text, max_words=150):
    excerpt = " ".join(str(text).split()[:max_words])
    return (f"Title: {title}\n\nArticle beginning:\n{excerpt}\n\n"
            f"Task:\n{CLICKBAIT_INSTRUCTION}\n\nAnswer only YES or NO.")


# ---------- Claims ----------

def extract_claims_prompt(article):
    return f"""Article:
{article}

Task:
Extract the 3 most important factual claims from this article related to
animal epidemiology (disease incidence/prevalence, transmission routes,
affected species, outbreak locations and dates, morbidity/mortality rates,
risk factors, diagnostic or surveillance data).

A claim must be a factual, epidemiological statement that can potentially be
verified as TRUE or FALSE. Do NOT extract opinions, questions, recommendations,
emotional statements, vague statements or general background information.

Return exactly 3 claims in this format:
CLAIM 1: ...
CLAIM 2: ...
CLAIM 3: ..."""


def parse_claims(response):
    claims = []
    for line in response.replace("*", "").splitlines():
        m = re.match(r"^\s*(?:claim\s*)?([1-3])\s*[:.)\-]\s*(.+)$",
                     line.strip(), flags=re.IGNORECASE)
        if m and len(m.group(2).strip()) > 15:
            claims.append(m.group(2).strip())
    return claims[:3]


def verify_claim_prompt(claim):
    return f"""Evaluate the following factual claim in the context of {DOMAIN}.

Claim: {claim}

Base your evaluation on established veterinary and epidemiological knowledge
(WOAH guidelines, peer-reviewed literature, recognized surveillance data).

TRUE = scientifically supported and consistent with established knowledge.
FAKE = scientifically false, misleading, exaggerated or contradicted by
established knowledge.
UNCERTAIN = not enough established evidence, too recent or unconfirmed, or
dependent on context not provided.

Answer with exactly one word: TRUE, FAKE or UNCERTAIN."""


def parse_verdict(response):
    r = response.upper()
    if re.search(r"\bUNCERTAIN\b", r):
        return ABSTAIN
    if re.search(r"\bFAKE\b", r):
        return FAKE
    if re.search(r"\bTRUE\b", r):
        return TRUE
    return ABSTAIN
