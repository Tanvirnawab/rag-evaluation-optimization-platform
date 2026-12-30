# Evaluation

This guide explains what the scores mean, how to write questions, and how to read comparisons and diagnostics. The exact formulas and edge cases are in [architecture.md](architecture.md#metric-semantics).

## Metrics

Every score is between 0 and 1 and names its provider. A missing score shows as `n/a` with a reason. It never counts as 0: averages leave it out, and `n` says how many questions had a value.

### Retrieval

These four are exact. They compare the retrieved chunks with the evidence you gave. `k` is the `top_k` of the pipeline. A chunk hits a quote when it holds at least half of it.

| Metric | Question it answers |
|---|---|
| Recall@k | How much of the evidence was found? |
| Precision@k | How many of the retrieved chunks hold evidence? |
| MRR | How high is the first useful chunk? It is 1 divided by its rank. |
| NDCG@k | How close are the useful chunks to the top? 1 means perfect order. |

**Example.** A question has two pieces of evidence. The chunk at rank 2 holds one, the chunk at rank 4 holds the other.

| | `top_k` = 5 | `top_k` = 3 |
|---|---|---|
| Recall@k | 2 of 2 = 1.00 | 1 of 2 = 0.50 |
| Precision@k | 2 of 5 = 0.40 | 1 of 3 = 0.33 |
| MRR | 1/2 = 0.50 | 1/2 = 0.50 |
| NDCG@k | 0.65 | 0.39 |

Look at recall first. Evidence that is not retrieved cannot reach the answer. Precision is low by nature when a question has one piece of evidence: with `top_k` = 5, a perfect search then scores 0.20.

### Answers

The examples use this question, text and answer:

- Question: "How many days of paid annual leave do permanent employees get?"
- Retrieved: "Permanent employees receive 27 days of paid annual leave per calendar year."
- Answer: "Permanent employees receive 27 days of paid annual leave. Contractors receive 10 unpaid days."

| Metric | Question it answers | Example |
|---|---|---|
| Faithfulness | Is the answer supported by the retrieved text? | The second sentence is not supported. A judge that finds 1 of 2 statements supported gives 0.50. The heuristic gives 0.70, the mean word share of 1.0 and 0.4. |
| Hallucination, lower is better | How much of the answer has no support? | Heuristic: 1 of 2 sentences has under half of its words in the text, so 0.50. |
| Answer relevancy | Does the answer address the question? | Two embeddings that point the same way give 1. The vectors (1, 0) and (0.8, 0.6) give 0.80. |
| Answer correctness | Does the answer agree with the reference answer? | Reference "27 days per calendar year.", answer "27 days per year.": the heuristic gives 0.89. |
| Citation accuracy | Do the citations point to evidence? | The answer cites `[1]`, `[3]` and `[7]`. Only chunk 1 holds evidence, and chunk 7 does not exist: 1/3 = 0.33. |

Citation accuracy is always exact. It is 0 when the answer cites nothing.

### Latency and cost

- **Latency p50 and p95** come from the questions that succeeded. They include query embedding, search, reranking and generation, but not indexing, model loading or judging. Four questions that take 100, 120, 140 and 400 ms give a p50 of 130 ms and a p95 of 361 ms.
- **Cost** covers answer generation, not judge calls. A question with 1,200 prompt tokens and 100 answer tokens, at 0.50 and 1.50 USD per million, costs 0.00075 USD. An experiment reports the sum over its questions.

## Heuristic and LLM-judged scores

Citation accuracy aside, answer metrics have two possible providers:

| | Heuristic | LLM-judged |
|---|---|---|
| Used when | No key is set, or the judge libraries are not installed | `LLM_API_KEY` is set and the image was built with `INSTALL_JUDGES=1` |
| Faithfulness | Share of each sentence's words found in the retrieved text | RAGAS checks each statement against the text |
| Hallucination | Share of sentences with under half of their words in the text | DeepEval: share of retrieved chunks that the answer contradicts |
| Answer relevancy | Similarity of question and answer embeddings | RAGAS writes questions that the answer would fit, and compares them with yours |
| Answer correctness | Word overlap (F1) with the reference answer | RAGAS: 75% matching statements, 25% embedding similarity |
| Cost | Free | Several LLM calls per question |

The heuristics compare words, not meaning. For the reference "27 days per calendar year.", the wrong answer "28 days per calendar year." scores 0.80. The correct full sentence "Permanent employees receive 27 days of paid annual leave per calendar year." scores only 0.59.

The mock generator copies sentences from the retrieved text. In mock mode, faithfulness is therefore close to 1 and hallucination close to 0 whatever the pipeline does. The mock's fixed sentence for "nothing found" claims nothing, so it scores 1 and 0 too. Use the retrieval metrics and citation accuracy to compare pipelines there.

If a judge call fails, that score is `n/a` with the reason. The platform does not replace it with a heuristic one. The platform does not record the judge model, so do not compare judged scores from before and after a change of `JUDGE_MODEL`.

## Ground truth

A question can carry two kinds of ground truth. Both are optional.

- **Evidence** says where the answer is. Without it, the retrieval metrics and citation accuracy are `n/a`.
- **A reference answer** says what the answer is. Without it, answer correctness is `n/a`.

Evidence is a document title, usually with a quote from that document. The platform stores the quote as a character range. It does not depend on chunking, so the same questions work for every pipeline.

Evidence without a quote makes the whole document count. If no evidence of a question has a quote, the platform scores documents instead of chunks: only the first chunk of each document counts.

### Write a question file

Suppose the dataset has this document, uploaded as `refund-policy.md`:

```markdown
# Refund policy

Customers can return a product within 30 days of delivery.
We send refunds to the original payment method within 5 working days.

Custom-made products cannot be returned.
```

This file imports into that dataset:

```json
{
  "questions": [
    {
      "text": "How long do customers have to return a product?",
      "reference_answer": "30 days from delivery.",
      "evidence": [
        {"document": "refund-policy", "quote": "Customers can return a product within 30 days of delivery."}
      ]
    },
    {
      "text": "Can I return a custom-made product, and how fast are refunds for other products?",
      "reference_answer": "Custom-made products cannot be returned. Other refunds arrive within 5 working days.",
      "evidence": [
        {"document": "refund-policy", "quote": "Custom-made products cannot be returned."},
        {"document": "refund-policy", "quote": "refunds to the original payment method within 5 working days"}
      ]
    },
    {
      "text": "Where are the rules for returns written down?",
      "evidence": [{"document": "refund-policy"}]
    }
  ]
}
```

Import it on **Datasets** in the **Questions** tab, or send it to the API:

```sh
curl -X POST http://127.0.0.1:8010/api/v1/datasets/DATASET_ID/questions \
  -H "Content-Type: application/json" --data-binary @questions.json
```

Format rules:

- `document` is the file name without its suffix.
- `quote` must match the stored text exactly and occur in it once. If it occurs twice, make it longer.
- Save the file as UTF-8 without a byte order mark.
- One file holds 1 to 5,000 questions. A question can have up to 4,000 characters and 50 pieces of evidence. Unknown fields are an error.
- An import adds questions. It stores all of them or none, and it refuses a question text that the dataset already has.

[`data/sample/questions.json`](../data/sample/questions.json) is a larger example.

### Write good questions

- Copy quotes from the text shown on **Datasets**, not from the PDF. PDF extraction can change spaces and line breaks.
- Quote the one or two sentences that answer the question. A chunk shorter than half of a quote can never hit it.
- Add separate evidence for each fact the question needs.
- Write questions as users ask them. If they repeat the words of the document, every search looks good.
- Keep reference answers short and complete.
- Use at least 10 questions, better 50 or more. With 10, one question moves an average by up to 0.1.

You cannot edit a question. Delete it and import it again. This makes a new question set, so run the experiments you want to compare again.

## Comparison

A comparison names a winner for a metric only when the difference can come from the pipeline. Otherwise the row says "Not comparable" and gives the first reason that applies:

| Reason shown | What to do |
|---|---|
| `datasets differ`, `dataset versions differ`, `question sets differ` | Run both pipelines again on the current dataset. Every document upload or delete makes a new version. |
| `a value is missing` | Open the experiment. It says why the metric is `n/a`. |
| `score providers differ` | One run is heuristic and the other LLM-judged. Run both with the same setup. |
| `number of scored questions differs` | Some questions failed or have no score in one run. Fix the cause and run it again. |
| `generation providers differ` | Latency and cost only. The mock is free and almost instant. |
| `prices are not configured` | Cost only. Set the prices, then run the experiment again. |
| `models differ` | Cost only. The settings hold one price pair, for one model. |

Several experiments can tie. The note `k differs` does not block the row: a larger `top_k` helps recall and usually hurts precision, so read the two together.

The guards check that runs are comparable, not that a difference is significant. A gap of 0.01 on 40 questions can be one question. Latency also depends on what else the machine was doing.

## Diagnostics

**Diagnostics** applies fixed rules to the stored scores of one experiment. A finding has a severity, the measured value next to its threshold, the affected questions and, if possible, a changed configuration.

| Finding | Fires when |
|---|---|
| Some questions failed | Any question ended with an error |
| Evidence is not retrieved | Mean recall is below 0.80 |
| Chunk boundaries cut the evidence | At least 10% of the questions with quotes have a cut quote |
| Answers are wrong or unsupported although the evidence was retrieved | Faithfulness below 0.70, hallucination above 0.30, or LLM-judged correctness below 0.50 |
| Answers are wrong or unsupported where evidence was missed or cut | The same limits, for questions with a retrieval problem |
| Evidence is retrieved but ranked low | Recall is at least 0.80, but MRR is below 0.50 or NDCG below 0.60 |
| Citations are wrong or missing | Citation accuracy is below 0.50 |
| One stage dominates the latency | p50 is at least 2 seconds, and one stage takes at least 60% of the time |
| Chunks are far larger than the evidence | The typical chunk is at least 15 times as long as its evidence |
| Most of the retrieved context is irrelevant | Recall is at least 0.90, but precision is below 0.15 |
| Long prompts drive the cost | At least 1,500 prompt tokens per question, and 20 times more prompt than answer tokens |

Some rules have further conditions. They are in [`rules.py`](../src/rageval/diagnostics/rules.py).

How to read them:

1. Start at the top. Findings are sorted by severity, and causes come before effects.
2. Open a few affected questions before you change anything. A wrong quote in the question file looks like a retrieval failure.
3. Treat a suggestion as an experiment to run, not as a promised gain. Create the pipeline, run it on the same dataset and compare.
4. A finding based on fewer than 10 questions has low severity and says that it is only a hint.
5. No finding means that no rule fired. It does not mean that the pipeline is good.

**LLM agent.** With a key, **Ask the LLM agent** makes one paid request that explains the metrics and findings. The platform checks the numbers in the reply. It marks a number that matches no stored value with `[unverified]` and lists it as a rejected claim. It does not check statements without numbers.

## Benchmarks

[`scripts/benchmark_scifact.py`](../scripts/benchmark_scifact.py) checks the retrieval code against public data. It runs the SciFact test split of the BEIR benchmark through dense, hybrid, and hybrid search with reranking. It then compares dense NDCG@10 with the value that the authors of `BAAI/bge-small-en-v1.5` published.

It needs the [local Python set-up](development.md#set-up) and Qdrant. In a POSIX shell:

```sh
docker compose up -d qdrant
PYTHONPATH=src python scripts/benchmark_scifact.py
```

In PowerShell, run `$env:PYTHONPATH = "src"` first and leave the prefix out.

- The first run downloads the data into `.cache/scifact` and embeds 5,183 abstracts. This takes minutes on a CPU. Later runs reuse the vectors.
- It writes `docs/benchmarks/scifact.json`. Use `--output` for another path.
- It uses the retrieval code directly. It needs no API and does not appear in the dashboard.
- It scores whole documents, because SciFact has no quotes in this form.
- Do not run experiments at the same time. They would distort the latency.
