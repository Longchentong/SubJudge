<h1 align="center">SubJudge</h1>

<p align="center">
  <strong>Personalized scoring from pairwise comparisons</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.33282"><img src="https://img.shields.io/badge/arXiv-2609.33282-b31b1b.svg" alt="Paper on arXiv, 2609.33282"></a>
  <a href="https://huggingface.co/datasets/LongChenTong/SubJudge-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-FFD21E.svg" alt="SubJudge-data on Hugging Face"></a>
</p>

<p align="center">
  <a href="#main-results">Results</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#pluriharms">PluriHarms</a> &nbsp;·&nbsp;
  <a href="#lapis">LAPIS</a> &nbsp;·&nbsp;
  <a href="#to-do">To-do</a>
</p>

**SubJudge** predicts how harmful a person will find a prompt or how much they will like a painting. We turn pairwise comparisons into [training labels](subjudge/scales.py) for [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B). On LAPIS, [Visual Enhancement](subjudge/visual.py) uses the model’s image features and a viewer’s past ratings to refine each prediction.

## Main results

| Benchmark | Metric | SubJudge |
|:--|:--|:--|
| [PluriHarms](#pluriharms) | MAE ↓ | Individual **0.1659** · Aggregated **0.2278** |
| [LAPIS](#lapis) | Mean Spearman’s ρ ↑ | **0.58785** across four settings |

## Quick start

Rebuild the PluriHarms training labels on CPU with Python 3.11 or 3.12. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

Download the two benchmark folders from [SubJudge-data](https://huggingface.co/datasets/LongChenTong/SubJudge-data). Skip this step if you already have them in `../SubJudge-data`.

```bash
hf download LongChenTong/SubJudge-data --repo-type dataset \
  --include 'pluriharms/*' --include 'lapis/*' --local-dir ../SubJudge-data
```

```bash
python -m subjudge.prepare pluriharms --labels-only \
  --data ../SubJudge-data --out ../subjudge-work/pluriharms
```

The output, `../subjudge-work/pluriharms/labels.parquet`, contains 9,789 rater–prompt pairs. Each `target` is a normalized Elo score between 0 and 1.

## Experiments

| Benchmark | GPUs | Dependencies |
|:--|--:|:--|
| PluriHarms | 4 | [`requirements-training.txt`](requirements-training.txt) |
| LAPIS | 1 | [`requirements-lapis.txt`](requirements-lapis.txt) |

Install each requirements file in a separate environment with a matching CUDA build of PyTorch. Each file includes the CPU dependencies.

Set these paths in each shell. Keep `WORK` private because it holds prompts and checkpoints. The data files refer to CSV rows by position, so preserve the original row order.

```bash
DATA=../SubJudge-data
MODEL=../Qwen3.5-9B
WORK=../subjudge-work
```

### PluriHarms

Point `HARM` to the [PluriHarms data directory](https://github.com/jl3676/PluriHarms-release) containing `annotations.csv` and `prompts.csv`. The evaluator reports individual and aggregated MAE using the fixed calibration maps in `SubJudge-data`.

```bash
HARM=../PluriHarms-release/data
python -m subjudge.prepare pluriharms --data "$DATA" --source "$HARM" --out "$WORK/pluriharms"
bash scripts/run_pluriharms.sh "$MODEL" "$HARM" "$DATA" "$WORK/pluriharms"
```

You can also evaluate the cached API baselines on CPU without training a model.

```bash
python -m subjudge.metrics pluriharms --source "$HARM" --data "$DATA"
```

### LAPIS

The [evaluator](lapis/evaluate.py) averages Spearman’s ρ over 200 held-out viewers. Each viewer provides 10 or 100 reference ratings. GIAA also holds out the query paintings.

| Protocol | 10 ratings | 100 ratings |
|:--|--:|--:|
| R&Y | 0.5305 | 0.6369 |
| GIAA | 0.5489 | 0.6351 |

Use the [LAPIS release](https://huggingface.co/datasets/asmaerten/LAPIS/tree/41b8c129ea4900283d9ee7fd46e9fc006813bdc1) with its `giaa/`, `piaa/` and `images/` directories intact.

```bash
ART=../LAPIS
python -m subjudge.prepare lapis --data "$DATA" --out "$WORK/lapis"
bash scripts/run_lapis.sh "$MODEL" "$ART" "$DATA" "$WORK/lapis"
```

## To-do

- [ ] Release the iNews code and main results.

## License

SubJudge is licensed under [CC BY 4.0](LICENSE). The [modified LLaMA-Factory modules](third_party/LLaMA-Factory/NOTICE) are licensed under [Apache 2.0](third_party/LLaMA-Factory/LICENSE). The datasets and model weights retain their own terms.
