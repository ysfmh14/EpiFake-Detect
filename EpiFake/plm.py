"""Fine-tuned PLMs: dynamic label mapping + splitting into 512-token chunks."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import config as cfg
from .cache import text_id

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plm_tokenizers, plm_models, plm_maps = {}, {}, {}
plm_cache = {}


def resolve_plm_mapping(name, model):
    if name in cfg.PLM_LABEL_OVERRIDE:
        return cfg.PLM_LABEL_OVERRIDE[name]
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    fake_kw = ("fake", "false", "misinfo", "unreliable", "rumor", "hoax")
    true_kw = ("true", "real", "reliable", "genuine", "credible")
    fake_id = true_id = None
    for i, label in id2label.items():
        if any(k in label for k in fake_kw):
            fake_id = i
        elif any(k in label for k in true_kw):
            true_id = i
    if fake_id is None or true_id is None:
        print(f"  ATTENTION {name} : id2label={id2label} non explicite. "
              f"Convention du dataset utilisée (0=TRUE, 1=FAKE). "
              f"VÉRIFIE avec PLM_LABEL_OVERRIDE.")
        return {"true_id": 0, "fake_id": 1}
    return {"true_id": true_id, "fake_id": fake_id}


def load_plms(hf_token):
    for name, repo in cfg.PLM_MODELS.items():
        print(f"Chargement PLM {name} ({repo})")
        tok = AutoTokenizer.from_pretrained(repo, token=hf_token)
        model = AutoModelForSequenceClassification.from_pretrained(
            repo, token=hf_token).to(DEVICE).eval()
        plm_tokenizers[name], plm_models[name] = tok, model
        plm_maps[name] = resolve_plm_mapping(name, model)
        print(f"  id2label = {model.config.id2label} -> mapping {plm_maps[name]}")


@torch.no_grad()
def plm_probs(name, text):
    """Return (p_true, p_fake) averaged over chunks, or None if the text is empty."""
    tid = text_id(text)
    if tid is None:
        return None
    ck = (name, tid)
    if ck in plm_cache:
        return plm_cache[ck]

    tok, model, mp = plm_tokenizers[name], plm_models[name], plm_maps[name]
    ids = tok(str(text), add_special_tokens=False)["input_ids"]
    body = 512 - tok.num_special_tokens_to_add(pair=False)
    chunks = [ids[i:i + body] for i in range(0, len(ids), body)][:cfg.PLM_MAX_CHUNKS]
    chunks = chunks or [[]]
    batch = [tok.build_inputs_with_special_tokens(c) for c in chunks]
    enc = tok.pad({"input_ids": batch}, return_tensors="pt")
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    probs = torch.softmax(model(**enc).logits, dim=-1).mean(dim=0).cpu().numpy()

    res = (float(probs[mp["true_id"]]), float(probs[mp["fake_id"]]))
    plm_cache[ck] = res
    return res
