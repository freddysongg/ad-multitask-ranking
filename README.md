# Offline ad ranking

Can predicting clicks alongside conversions improve the ranking of ad impressions? This project compares multitask models with linear and direct conversion-prediction baselines on the Criteo attribution dataset. It includes training, evaluation, and small scoring and feedback-replay experiments.

## Findings

- On a seven-day conversion target, the MMoE model's mean average-precision gap against a linear baseline rose from -0.0040 with 240,000 training rows to +0.0016 with one million rows. Against a direct joint model at one million rows, the gap was -0.00003; a fixed-seed, user-level bootstrap interval included zero. More data also changed training steps and feature coverage. [Scale comparison](results/seven_day_scale_comparison.json) · [Baseline audit](results/mtl_value_audit.json)
- A lower click-loss weight did not meet its prespecified holdout criterion, and a comparison of seven- and thirty-day targets did not establish a horizon effect. [Holdout](results/holdout_evaluation_comparison.json) · [Horizon study](results/horizon_study_results.json)
- The [interactive case study](case_study.html) presents an earlier 3M-row, 30-day validation comparison. It is useful for inspecting that experiment, but predates the later analyses above. Its training labels were not all mature at evaluation time, so it is not a walk-forward evaluation. [Timing audit](results/temporal_validity_audit.json)

These are offline comparisons of shown impressions, not evidence of online lift. The source does not include unshown candidates or actual label-ingestion timestamps. The feedback replay uses synthetic report arrival, not a production deployment.

## Explore and check

Open `case_study.html` locally for the earlier comparison, or inspect the JSON and plots in `results/` for the later studies. With Python 3.11–3.15 and [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync --locked
uv run --locked python pilot.py --self-check
uv run --locked pytest -q
uv run --locked python build_case_study.py
```

The last command rebuilds the standalone HTML from the checked-in template and archived results. Some tests read the checked-in row-level archives. Full training and later scoring runs require source data, saved checkpoints, and Modal resources; they are not included in the commands above and may incur charges.

## Data

The experiments use Criteo's [Attribution Modeling for Bidding dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset/tree/904188a63cbad78bee43cd26ff5ee4ac77903986), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset card requests citation of Eustache Diemert, Julien Meynet, Damien Lefortier, and Pierre Galland, [“Attribution Modeling Increases Efficiency of Bidding in Display Advertising”](https://arxiv.org/abs/1707.06409), AdKDD & TargetAd Workshop, 2017.

The project filters and splits impressions, derives labels and evaluation slices, and stores predictions and summaries from those processed records. These are changes to the source data, not the original dataset. Check the dataset license for its noncommercial, attribution, and share-alike conditions when using or redistributing applicable material. Dataset terms are separate from any license for this repository's code; review the tracked row-level artifacts and repository history before sharing them.
