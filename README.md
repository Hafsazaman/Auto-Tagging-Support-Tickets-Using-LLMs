# Auto-Tagging Support Tickets Using LLMs

Automatically classify free-text customer support tickets into predefined categories using Large Language Models. This project compares three approaches — zero-shot prompting, few-shot prompting with semantic retrieval, and a fine-tuned transformer classifier — and outputs the top-3 most probable tags per ticket with confidence scores.

## Objective

Build an end-to-end pipeline that takes raw support ticket text and returns a ranked list of relevant tags, then quantitatively compare prompt-engineering approaches against a fine-tuned baseline to understand the accuracy/cost trade-offs.

## Dataset

The notebook is designed to work with the Customer Support Tickets dataset (CSV format with `Ticket Description` and `Ticket Type` columns). The five tag categories used are:

- Refund request
- Technical issue
- Cancellation request
- Product inquiry
- Billing inquiry

If you don't have a dataset, the notebook can fall back to a synthetic one for testing the pipeline.

## Approaches Compared

**Zero-shot classification** — The LLM is given the ticket text and the list of allowed tags with definitions, and asked to rank the top 3. No examples are provided. This is the cheapest approach and works out of the box, but accuracy depends heavily on model size and prompt clarity.

**Few-shot classification with dynamic retrieval** — For each test ticket, the 5 most semantically similar labeled tickets are retrieved from the training pool using sentence-transformer embeddings and injected into the prompt as examples. This usually lifts accuracy significantly over zero-shot with minimal extra effort.

**Fine-tuned DistilBERT** — A DistilBERT classifier head is fine-tuned on the labeled training data for 4 epochs. Top-3 tags are extracted from the softmax output. Cheaper at inference time than an LLM API call and typically the most accurate once you have a few hundred labeled examples.

## Project Structure

```
.
├── auto_tagging.ipynb          # Main notebook with all three approaches
├── README.md                   # This file
└── customer_support_tickets.csv  # Your dataset (not included)
```

## Requirements

The notebook installs everything in its first cell, but for reference the key libraries are:

- `transformers==4.44.2`
- `datasets==2.21.0`
- `sentence-transformers==3.0.1`
- `scikit-learn`
- `pandas`, `numpy`, `matplotlib`, `seaborn`
- `torch` with CUDA support recommended for fine-tuning
- `openai==1.40.0` (optional, only if using the OpenAI backend)

## How to Run

### Google Colab (recommended)

Upload the notebook to Colab, switch the runtime to GPU (Runtime → Change runtime type → T4 GPU), then mount your Drive and upload your dataset to `/content/drive/MyDrive/customer_support_tickets.csv`. Run all cells in order.

### Local Jupyter

Clone or download the notebook, place your CSV in the same directory, update the `file_path` variable in the data-loading cell, and run the notebook end to end. A GPU is strongly recommended for the fine-tuning section.

## Choosing the LLM Backend

The notebook supports two backends, controlled by the `USE_OPENAI` flag.

When set to `True`, calls go to OpenAI's `gpt-4o-mini` model. This gives the best quality but requires an API key set in the `OPENAI_API_KEY` environment variable, and costs a few cents per evaluation run.

When set to `False`, the notebook uses Google's free `flan-t5-base` model running locally via Hugging Face Transformers. No API key needed, but accuracy on structured-output tasks is noticeably lower. For a fairer comparison without paying for an API, swap in `flan-t5-large` or a larger instruct model.

## Output Format

Every approach returns the same schema, making side-by-side comparison straightforward:

```json
{
  "ticket": "I was double-charged this month and would like a refund please.",
  "top_3_tags": [
    {"tag": "Billing inquiry", "score": 0.87},
    {"tag": "Refund request", "score": 0.74},
    {"tag": "Product inquiry", "score": 0.05}
  ]
}
```

## Evaluation Metrics

Because the task is ranked top-3 prediction, the notebook reports three ranking-aware metrics on a stratified holdout set:

- **Top-1 accuracy** — was the correct tag ranked first?
- **Top-3 accuracy (Recall@3)** — was the correct tag anywhere in the top 3?
- **Mean Reciprocal Rank (MRR)** — average of `1/rank` of the correct tag, capturing how high it was ranked

A confusion matrix and per-ticket error analysis are also included to help diagnose where each approach struggles.

## Expected Results

On a clean dataset of a few thousand tickets, you can typically expect something like:

| Approach | Top-1 | Top-3 | MRR | Notes |
|----------|-------|-------|-----|-------|
| Zero-shot (gpt-4o-mini) | ~0.65 | ~0.85 | ~0.75 | No training needed |
| Few-shot (k=5, gpt-4o-mini) | ~0.78 | ~0.92 | ~0.84 | Big lift over zero-shot |
| Fine-tuned DistilBERT | ~0.82 | ~0.95 | ~0.88 | Best, cheapest at inference |

Actual numbers depend heavily on dataset quality, label noise, and the LLM backend. With Flan-T5-base instead of GPT-4o-mini, expect zero-shot and few-shot numbers to drop substantially due to the smaller model's difficulty producing structured JSON.

## Skills Demonstrated

This project covers prompt engineering for classification, LLM-based text categorization, zero-shot and few-shot learning techniques, dynamic example retrieval with sentence embeddings, fine-tuning transformer models for downstream tasks, and multi-class ranking with proper evaluation metrics.

## Limitations and Future Work

The current implementation treats classification as single-label (one true tag per ticket). Many real-world tickets touch multiple categories — a true multi-label setup with a per-tag binary head would handle this better. The fine-tuned model also won't generalize to new tag categories without retraining, whereas the LLM approaches can absorb new categories just by editing the prompt.

Possible extensions include LoRA fine-tuning a small instruct LLM (Llama 3 8B or Mistral 7B) for a true LLM fine-tune comparison, adding a confidence threshold to route low-confidence predictions to human review, treating the problem as multi-label, and logging predictions in production to retrain monthly and combat drift.

## License

This project is provided for educational purposes. Adapt it for your own datasets and use cases.
