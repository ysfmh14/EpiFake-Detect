"""Hugging Face authentication. The token is NEVER written in the code.

Colab: Secrets (key icon) -> "HF_TOKEN"; local: export HF_TOKEN=...
"""
import os


def get_hf_token():
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        raise RuntimeError(
            "HF_TOKEN introuvable. Colab : icône clé (Secrets) -> ajoute HF_TOKEN "
            "et active « Accès au notebook ». Local : export HF_TOKEN=...")
    try:
        from huggingface_hub import whoami, login
        print("Hugging Face connecté en tant que :", whoami(token=token)["name"])
        os.environ["HF_TOKEN"] = token
        login(token=token, add_to_git_credential=False)
    except Exception as e:
        raise RuntimeError(
            "Token Hugging Face invalide ou révoqué. Crée-en un nouveau sur "
            "huggingface.co/settings/tokens.") from e
    return token
