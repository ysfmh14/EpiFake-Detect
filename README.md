# EpiFake-Detect: fake news detection in animal epidemiology

**Abstract**

Misinformation about animal diseases threatens the One Health approach by spreading false claims about outbreaks, zoonoses and vaccines, potentially causing panic, trade restrictions and delays in health responses. This is particularly problematic for event-based surveillance (EBS) systems such as PADI-web, which rely on online news to detect early outbreak signals and are therefore vulnerable to rumors and unverified information. Automatic misinformation detection is hindered by the lack of annotated datasets for animal epidemiology, while manual annotation is costly and requires veterinary expertise. To address this gap, we propose EpiFake-Detect, a weak supervision approach combining three categories of labeling functions (LFs), each representing an independent, potentially noisy source of evidence that cannot reliably determine a news veracity on its own. First, content reliability LFs assess source credibility, writing style, coherence and supporting evidence. Each LF is formulated as a prompt submitted to Mistral, Llama and Qwen, and the final decision is determined by majority voting. Second, BERT, RoBERTa, PubMedBERT and BioMed-RoBERTa, fine-tuned on a general biomedical fake news dataset, provide additional predictions as LFs. Third, domain-specific rules derived from expert knowledge capture veterinary and epidemiological information. Each LF assigns a TRUE or FAKE label or abstains. Finally, the Snorkel LabelModel estimates LF accuracies and dependencies without ground-truth annotations and aggregates their votes into probabilistic labels with confidence scores. The resulting corpus provides scalable training data for animal health misinformation detection while reducing reliance on manual annotation.

**Label convention**: `TRUE = 0`, `FAKE = 1`, `ABSTAIN = -1`.
The label describes the veracity of the *reported claim*, not the quality of the text.

## Project structure

```
.
├── run.py                      # entry point
├── requirements.txt
├── data/                       # your input Excel file (git-ignored)
├── outputs/                    # results + LLM cache (git-ignored)
└── EpiFake/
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

1. Put your file in `data/` and adjust `EpiFake/config.py`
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
