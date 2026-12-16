"""NLI stage (optional): internal contradictions only.

Claims come from the article itself: "entailment" is circular
and brings no information. Only contradictions are used.
"""
import re

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import config as cfg
from .cache import cache, text_id
from .llm import free_memory

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_sentences(text):
    sents = re.split(r"(?<=[.!?])\s+", str(text).strip())
    return [s.strip() for s in sents if len(s.strip()) > 20]


@torch.no_grad()
def run_nli_stage(texts):
    tok = AutoTokenizer.from_pretrained(cfg.NLI_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.NLI_MODEL_NAME)
    model.to(DEVICE).eval()
    id2 = {int(k): str(v).upper() for k, v in model.config.id2label.items()}

    for text in tqdm(texts, desc="NLI"):
        tid = text_id(text)
        key = f"nli|article|{tid}"
        if key in cache:
            continue
        claims = cache.get(f"{cfg.CLAIM_MODEL}|claims|{tid}") or []
        sentences = split_sentences(text)
        contradiction = False
        if len(sentences) >= 2:
            for claim in claims:
                for i in range(0, len(sentences), 16):
                    batch = sentences[i:i + 16]
                    enc = tok(batch, [claim] * len(batch), return_tensors="pt",
                              padding=True, truncation=True, max_length=512)
                    enc = {k: v.to(DEVICE) for k, v in enc.items()}
                    probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
                    for row in probs:
                        j = int(row.argmax())
                        if "CONTRAD" in id2[j] and row[j] >= 0.80:
                            contradiction = True
                    if contradiction:
                        break
                if contradiction:
                    break
        cache.set(key, cfg.FAKE if contradiction else cfg.ABSTAIN)
    cache.save()
    del model, tok
    free_memory()
