# Snorkel weak labeling: fake news in animal epidemiology

A weak supervision pipeline (Snorkel) to detect misinformation in animal epidemiology
articles (PADI-web Animal Health 2021 dataset). It combines labeling functions (LFs)
based on LLMs, fine-tuned PLMs and rules, aggregated by a `LabelModel` (ensemble of seeds).

**Label convention**: `TRUE = 0`, `FAKE = 1`, `ABSTAIN = -1`.
The label describes the veracity of the *reported claim*, not the quality of the text.

## Project structure

```
.
├── run.py                      # entry point
├── requirements.txt
├── data/                       # your input Excel file (git-ignored)
├── outputs/                    # results + LLM cache (git-ignored)
└── weaklabel/
    ├── config.py               # ALL settings (files, models, options)
    ├── auth.py                 # Hugging Face authentication (token kept out of the code)
    ├── cache.py                # disk cache for LLM responses
    ├── sources.py              # credible / suspicious sources
    ├── prompts.py              # LLM prompts + parsing (YES/NO, claims, verdicts)
    ├── llm.py                  # sequential LLM loading + generation
    ├── nli.py                  # optional NLI stage
    ├── plm.py                  # fine-tuned PLMs (512-token chunking)
    ├── labeling_functions.py   # all LFs
    ├── evaluation.py           # metrics (when annotations are available)
    └── pipeline.py             # end-to-end orchestration
```

## Installation

```bash
pip install -r requirements.txt
```

## Hugging Face token

Never write it in the code.
- Local: `export HF_TOKEN=...`
- Colab: Secrets (key icon) -> `HF_TOKEN`, with "Notebook access" enabled.

## Usage

1. Put your file in `data/` and adjust `weaklabel/config.py`
   (`INPUT_FILE`, `TEXT_COLUMN`, `TITLE_COLUMN`, `LABEL_COLUMN`, `SAMPLE_SIZE`, ...).
2. Run:
   ```bash
   python run.py          # Colab: !python run.py
   ```
3. Results are written to `outputs/weak_labels_output.xlsx`:
   - sheet `all_labels`: every text with its Snorkel label and the vote of each LF
   - sheet `confident_only`: only the high-confidence labels

If `LABEL_COLUMN` is set, metrics are also computed
(`outputs/weak_labels_output_metrics.csv`).

## How it works

1. The LLMs (Mistral, Llama, Qwen) are loaded **one at a time**, answer all prompts,
   then are freed from memory; all responses are cached on disk.
2. The LFs only read the cache, which makes them fast and reproducible.
3. The `LabelModel` is trained with several seeds and the probabilities are averaged.

## Known limitations

- `lf_factcheck_phrasing` is highly predictive on this dataset: it should be discussed as a bias.
- The claim-level LF relies on a closed-book LLM with no access to external sources
  (hallucination risk).
