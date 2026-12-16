"""Central configuration: edit only this file to change the pipeline behavior."""

# Label convention (same as the dataset): TRUE = 0, FAKE = 1, ABSTAIN = -1
TRUE = 0
FAKE = 1
ABSTAIN = -1

# --- Files ---
INPUT_FILE = "data/Padi-web-Animal-Health-2021_val_200_annot_fake.xlsx"
OUTPUT_FILE = "outputs/weak_labels_output.xlsx"
CACHE_FILE = "outputs/llm_cache.pkl"

# --- Columns ---
TEXT_COLUMN = "text"
TITLE_COLUMN = "title"
LABEL_COLUMN = None          # e.g. "det_fake_label" if the data is annotated
SOURCE_COLUMN = "source"     # optional: source LFs are disabled if missing

# --- Sampling ---
SAMPLE_SIZE = 100            # None = use the whole file
RANDOM_STATE = 42

# --- Domain ---
DOMAIN = ("animal health and veterinary epidemiology (livestock, poultry, "
          "aquaculture, wildlife, companion animals and zoonoses)")

# --- LLMs (loaded sequentially) ---
LLM_MODELS = {
    "mistral": "mistralai/Mistral-7B-Instruct-v0.1",
    "llama": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}
CLAIM_MODEL = "llama"        # model used to extract and verify claims
USE_4BIT = True              # 4-bit quantization (recommended on T4/L4)
MAX_ARTICLE_TOKENS = 3000    # article truncation before building the prompt

# --- Fine-tuned PLMs ---
PLM_MODELS = {
    "BERT": "ysfmh14/fine_tuned_BERT",
    "RoBERTa": "ysfmh14/fine_tuned_RoBerta",
    "PubMedBERT": "ysfmh14/fine_tuned_PubMedBERT",
    "BioMed_RoBERTa": "ysfmh14/fine_tuned_BioMed_RoBerta",
}
PLM_LABEL_OVERRIDE = {}      # e.g. {"BERT": {"true_id": 0, "fake_id": 1}}
PLM_THRESHOLD = 0.70
PLM_MAX_CHUNKS = 4           # long articles are split into 512-token chunks

# --- Options ---
ENABLE_CLAIMS = True         # claim-level LF (closed-book LLM, hallucination risk)
ENABLE_CLICKBAIT = True      # LLM LF: is the title clickbait?
ENABLE_NLI = False           # NLI LF (only detects internal contradictions)
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
MIN_FAKE_CLAIMS = 2          # number of FAKE claims needed to label the article FAKE
ENABLED_LLM_LFS = None       # None = all; or a list of PROMPTS keys (ablations)

# --- Label model ---
SEEDS = [42, 52, 62, 72, 82, 92, 102]
CONFIDENCE_THRESHOLD = 0.70  # threshold for the 'confident_only' sheet
CLASS_BALANCE = None         # e.g. [0.5, 0.5] if the class prevalence is known
