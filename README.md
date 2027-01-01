<h1 align="center">Offline Ad Ranking</h1>

<p align="center">
  Predicting clicks and conversions together to rank ad impressions.
</p>

<p align="center">
  <a href="case_study.html">Case study</a> · <a href="results/seven_day_scale_comparison.json">Scale comparison</a> · <a href="results/mtl_value_audit.json">Baseline audit</a>
</p>

## Overview

This project compares multitask ranking models against linear and direct conversion-prediction baselines on Criteo's attribution dataset. It includes training, evaluation, scoring, and a feedback replay.

The models rank logged impressions by predicting clicks and conversions from impression-time features. The comparison is offline: it does not measure live lift, and the dataset does not include unshown candidates or actual label-ingestion timestamps. The feedback replay uses synthetic report arrival.

## What I built

- A multi-gate mixture-of-experts (MMoE) model and baseline models for click and conversion prediction.
- Training and evaluation pipelines for seven-day and thirty-day conversion targets, including holdout and timing checks.
- An interactive [case study](case_study.html) and archived results, plots, scoring, and feedback replay experiments.

## Results

On the seven-day target, the MMoE model's average-precision gap against a linear baseline rose from -0.0040 at 240,000 training rows to +0.0016 at one million. At one million rows, its gap against a direct conversion model was -0.00003, with a user-level bootstrap interval spanning zero. Training steps and feature coverage also changed with scale. See the [scale comparison](results/seven_day_scale_comparison.json) and [baseline audit](results/mtl_value_audit.json).

The case study covers an earlier 30-day comparison; its training labels were not all mature at evaluation time, so it is not a walk-forward evaluation. See the [timing audit](results/temporal_validity_audit.json).

## Local setup

With Python 3.11–3.15 and [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync --locked
uv run --locked python pilot.py --self-check
uv run --locked pytest -q
```

Open `case_study.html` locally to explore the earlier comparison. Run `uv run --locked python build_case_study.py` to rebuild it from the archived results. Some tests read the checked-in row-level archives. Full training and later scoring runs require source data, saved checkpoints, and Modal resources and may incur charges.

## Data and attribution

The experiments use Criteo's [Attribution Modeling for Bidding dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset/tree/904188a63cbad78bee43cd26ff5ee4ac77903986), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset card requests citation of Eustache Diemert, Julien Meynet, Damien Lefortier, and Pierre Galland, [“Attribution Modeling Increases Efficiency of Bidding in Display Advertising”](https://arxiv.org/abs/1707.06409), AdKDD & TargetAd Workshop, 2017.

The project filters and splits impressions, derives labels and evaluation slices, and stores predictions and summaries from those processed records. Check the dataset license's noncommercial, attribution, and share-alike conditions when using or redistributing applicable material. These terms are separate from any license for this repository's code.
