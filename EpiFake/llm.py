"""LLM stage: one model at a time, all responses cached."""
import gc

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from . import config as cfg
from .cache import cache, md5, text_id
from .prompts import (PROMPTS, build_yes_no_prompt, parse_yes_no, has_title,
                      build_clickbait_prompt, extract_claims_prompt,
                      parse_claims, verify_claim_prompt, parse_verdict)


def clickbait_id(title, text):
    return md5(f"{title}||{text}")


def load_causal_lm(name, hf_token):
    tok = AutoTokenizer.from_pretrained(name, token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = dict(token=hf_token, device_map="auto")
    if cfg.USE_4BIT and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = torch.float16
    try:
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    except TypeError:                       # older transformers versions
        kwargs.pop("dtype", None)
        kwargs["torch_dtype"] = torch.float16
        model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return tok, model


def free_memory():
    """Call AFTER `del model, tok` in the caller."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def truncate_to_tokens(text, tok, max_tokens=cfg.MAX_ARTICLE_TOKENS):
    """Truncate the ARTICLE (not the prompt) so the instruction is never cut."""
    ids = tok(text, add_special_tokens=False, truncation=True,
              max_length=max_tokens)["input_ids"]
    return tok.decode(ids, skip_special_tokens=True)


@torch.no_grad()
def generate(tok, model, user_prompt, max_new_tokens):
    messages = [{"role": "user", "content": user_prompt}]
    formatted = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    # add_special_tokens=False: the chat template already contains the BOS
    inputs = tok(formatted, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def llm_vote_keys(mkey, tid):
    return [f"{mkey}|{pk}|{tid}" for pk in PROMPTS]


def run_llm_stage(items, hf_token):
    """items: list of (text, title). Fill the cache, then free each model."""
    for mkey, mname in cfg.LLM_MODELS.items():
        do_claims = cfg.ENABLE_CLAIMS and mkey == cfg.CLAIM_MODEL

        pending = []
        for t, title in items:
            tid = text_id(t)
            missing = any(k not in cache for k in llm_vote_keys(mkey, tid))
            if do_claims and f"{mkey}|claims|{tid}" not in cache:
                missing = True
            if (cfg.ENABLE_CLICKBAIT and has_title(title)
                    and f"{mkey}|clickbait|{clickbait_id(title, t)}" not in cache):
                missing = True
            if missing:
                pending.append((t, title, tid))

        if not pending:
            print(f"[{mkey}] tout est déjà en cache.")
            continue

        print("\n" + "=" * 70)
        print(f"CHARGEMENT {mkey} : {mname}  ({len(pending)} textes à traiter)")
        print("=" * 70)
        tok, model = load_causal_lm(mname, hf_token)

        for i, (text, title, tid) in enumerate(tqdm(pending, desc=mkey)):
            article = truncate_to_tokens(text, tok)

            for pk, spec in PROMPTS.items():
                key = f"{mkey}|{pk}|{tid}"
                if key in cache:
                    continue
                resp = generate(
                    tok, model,
                    build_yes_no_prompt(article, spec["instruction"]), 5)
                cache.set(key, parse_yes_no(resp))

            if cfg.ENABLE_CLICKBAIT and has_title(title):
                ckey = f"{mkey}|clickbait|{clickbait_id(title, text)}"
                if ckey not in cache:
                    resp = generate(
                        tok, model, build_clickbait_prompt(title, text), 5)
                    cache.set(ckey, parse_yes_no(resp))

            if do_claims and f"{mkey}|claims|{tid}" not in cache:
                resp = generate(tok, model, extract_claims_prompt(article), 200)
                claims = parse_claims(resp)
                cache.set(f"{mkey}|claims|{tid}", claims)
                for claim in claims:
                    vkey = f"{mkey}|verify|{md5(claim)}"
                    if vkey not in cache:
                        resp = generate(tok, model, verify_claim_prompt(claim), 10)
                        cache.set(vkey, parse_verdict(resp))

            if (i + 1) % 20 == 0:
                cache.save()

        cache.save()
        del model, tok
        free_memory()
        print(f"[{mkey}] terminé, modèle libéré.")
