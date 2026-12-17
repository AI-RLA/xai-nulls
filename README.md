# xai-nulls

Null maps, a null-map test and a localisation correction for quantitative XAI evaluation
metrics, with the benchmark code and results behind the paper

> L. Niehaus, P. Wachter, J. Schöning. *Can a Gaussian Blob Beat Real Saliency Maps? Testing
> Quantitative XAI Evaluation Metrics with Null Maps on Agricultural Images.* 47. GIL-Jahrestagung
> 2027, Lecture Notes in Informatics. Accepted.

A null map looks like a saliency map but is unrelated to the content of the image being explained:
a constant, uniform noise, a centred Gaussian blob at five widths, or the model's mean Grad-CAM map
over held-out images. A metric that rates a null map as highly as a real saliency map does not measure what it
is named after. We test eighteen [Quantus](https://github.com/understandable-machine-intelligence-lab/Quantus)
metric implementations on ten agricultural classification models. Where the definition does not
already decide the verdict, real saliency maps beat every null map in only **31 of 78**
metric–model tests (`results/metric_verdicts_summary.csv`).

![The eight null maps beside a PlantVillage test image and its ResNet50 Grad-CAM map](paper/figures/fig_null_maps.png)

*The eight null maps (Fig. 1 of the paper). Top: a PlantVillage test image, its ResNet50 Grad-CAM
map, and the constant, noise and mean Grad-CAM null maps. Bottom: the centred blob at five widths
σ. Orange: the image's annotation. Under each map: its mean score for the Pointing Game / Relevance
Rank Accuracy, as Quantus ships them. Every blob scores about as well as the model's Grad-CAM map.*

The repository has two parts.

| Part | What it is | Needs |
|---|---|---|
| [`xai_nulls/`](xai_nulls/) | The package: the eight null maps, the test and the correction | numpy |
| `src/`, `tests/`, `results/` | The benchmark: five datasets, two architectures, six XAI methods, eighteen metrics | the pinned environment below, a GPU for training and attribution |

## The package

```bash
pip install ./xai_nulls
```

```python
from xai_nulls import nulls, admissibility, correction

family = nulls.family(size=224, heldout_attributions=heldout_maps)    # the eight null maps
res = admissibility.admissible(real_scores, null_scores, higher_is_better=True)   # the test
r = correction.quantus_corrected_scores(metric, maps, masks, images)  # the correction (Eq. 1)
```

[xai_nulls/README.md](xai_nulls/README.md) explains each step and its caveats.
[xai_nulls/examples/quantus_example.py](xai_nulls/examples/quantus_example.py) runs all three with
Quantus on a toy model in under a minute.

## The benchmark

| Axis | Values |
|---|---|
| Datasets | PlantVillage (38 classes), DeepWeeds (9), PlantSeg (15-disease subset), BRACOL (5), CarrotWeeds (5-class per-plant chips of a detection dataset). Pixel annotations on PlantVillage, PlantSeg and BRACOL, box annotations on CarrotWeeds, none on DeepWeeds |
| Architectures | ResNet50 and ViT-B/16, ImageNet-pretrained via `timm`: ten models, test-split quality in `results/model_quality.csv` |
| XAI methods | Grad-CAM, Integrated Gradients, KernelSHAP, LIME (ResNet50); Attention Rollout, ViT-Grad-CAM, Integrated Gradients, KernelSHAP, LIME (ViT-B/16) |
| Null maps | `constant`, `random_uniform`, `centred_gaussian@s{20,40,56,70,100}`, `dataset_mean` |
| Metrics | faithfulness: Faithfulness Correlation, Pixel-Flipping, Monotonicity Correlation · robustness: Max-Sensitivity · complexity: Sparseness, Complexity, Effective Complexity · localisation: Pointing Game, Attribution Localisation, Top-K Intersection, Relevance Rank Accuracy, Relevance Mass Accuracy, AUC · randomisation: MPRT, Random Logit · axiomatic: Completeness, Non-Sensitivity, Input Invariance |

![One test image from each of the five datasets](paper/figures/fig_datasets.png)

*One test image from each dataset as the models see it, at 224 × 224 pixels (Fig. 2 of the
paper). The orange outline is the annotation that the localisation metrics score against.
DeepWeeds has none.*

### Results

![Alluvial diagram of how the 168 metric–model tests divide into verdicts](paper/figures/fig_overview.png)

*How the 168 tests divide (Fig. 3 of the paper). A test is one metric on one model, and band
widths count tests. For eight metrics, the definition predetermines the verdict. Non-Sensitivity
passes for a reason unrelated to the map, so its 10 tests are excluded. The other 78 tests are
open. For faithfulness, the fourth column counts the tests that keep their verdict on two further
training seeds. For localisation, the verdicts are measured again after the correction, and then
against image-only maps.*

![Grid of verdicts, one row per metric and one cell per model](paper/figures/fig_verdicts.png)

*The verdict of every test (Fig. 4 of the paper, drawn from `metric_verdicts.csv` and
`seed_verdicts.csv`). Each row is one metric and each cell one model; R50 is ResNet50 and ViT is
ViT-B/16. The shaded block holds the open tests. A dark corner marks an open test whose verdict
changes on a further training seed. DeepWeeds has no annotations. Expected: the verdict the
definition predetermines. Open: the verdict has to be measured. R: scored with a minimal repair of
a defect in the shipped code (`quantus_coverage.csv`). Pass counts the passes in a row. Null
ahead counts the tests with a null map ahead. Any, tied: every image-independent null map scores the optimum. A blob without a
width: the five blobs score alike.*

Every number in the paper comes from a file in `results/`. `tests/test_abstract_claims.py` pins
the counts the paper quotes to these files. [PARAMETERS.md](PARAMETERS.md) lists every training,
method and metric setting, and every variant of the evaluation behind the stability counts of
Sect. 5.3 ("Variants of the 78 open tests"). [TERMS.md](TERMS.md) defines the paper's terms.

| File | Content |
|---|---|
| `metric_verdicts_summary.csv`, `metric_verdicts.csv` | The verdict of every metric–model test: best real map against best null map, 95% paired bootstrap interval |
| `metric_verdicts_{content_faithfulness,n400,nodc,repeats}.csv`, `seed_verdicts.csv`, `gate_robustness.csv`, `robustness_table.csv`, `sampling_stability*.csv` | The stability checks: other image samples, sample sizes, training seeds and test variants |
| `quantus_localisation.csv`, `prior_corrected_localisation.csv` | The six localisation metrics against the null maps, raw and corrected |
| `quantus_coverage.csv`, `localisation_repairs*.csv` | The metrics with a defect as shipped and their minimal repairs; the Pointing Game and Relevance Mass Accuracy without their two shipped choices |
| `faithfulness_scores_<dataset>_<arch>.csv` | Mean scores per method and metric |
| `controls/*_per_image_*.csv` | Per-image scores, the input of the test |
| `model_quality*.csv`, `train_<dataset>_<arch>*.json` | Test-split quality and training histories |
| `dataset_class_counts.csv`, `dataset_mask_coverage.csv`, `*_manifest.csv` | Dataset counts, annotation coverage, and the image–annotation pairs |

### Environment

Python 3.11 with the versions pinned in [requirements.txt](requirements.txt): Quantus 0.5.3,
torch 2.5.1, timm 1.0.11, captum 0.7.0. `bash src/setup_env.sh` creates `.venv/`. The torch
wheels are built for CUDA 12.4, so a GPU needs an NVIDIA driver that supports CUDA 12.4. The
CPU-only steps need the same environment, without the GPU. Run every script from the repository
root as `python src/<script>.py`; `src/` is not a package.

### Running the jobs

Every step of the pipeline is a job file in `src/slurm/`. Its header comment names its array
tasks, inputs and outputs, and the jobs that must have finished before it. Each job activates
`.venv/` itself and writes its log to `logs/`.

**On Slurm.** The jobs were written for the authors' cluster. Before use, adapt `--account`,
`--partition` and the GPU names in `--gres` to yours: `ampere80` and `ampere40` are A100 cards
with 80 and 40 GB, and `1g.20gb` is a MIG slice of an A100 with 20 GB. Options on the command line
override the `#SBATCH` lines (`sbatch --gres=gpu:<yours>:1 src/slurm/train.sbatch`), and
`sbatch --dependency=afterok:<job id>` chains a job to the one it needs.
`sbatch src/slurm/verdicts.sbatch run src/<script>.py [args]` runs any CPU-only script as a job.

**Without Slurm.** `src/slurm/run_local.sh` runs a job on the current machine, one array task after
the other, and logs each task to `logs/<job>_local_<task>.log`:

```bash
bash src/slurm/run_local.sh train                     # same as: sbatch src/slurm/train.sbatch
bash src/slurm/run_local.sh --tasks 1,3 train         # only array tasks 1 and 3
bash src/slurm/run_local.sh verdicts figures          # job arguments as with sbatch
```

Every `sbatch src/slurm/<job>.sbatch` below works the same way as
`bash src/slurm/run_local.sh <job>`. Do not start an array job with plain `bash`: it does not know
which task to run, and stops with an error. The runner ignores the `#SBATCH` resource lines, so the
job gets whatever GPU the machine has. The jobs fall into three groups by the GPU they were written
for:

| Jobs | Written for | On a smaller GPU |
|---|---|---|
| `train`, `explain`, `plantseg`, `carrotweeds`, `bracol`, `bracol_vit`, `seeds`, `seeds_nulltest`, `seeds_fixedsplit` (training and attribution) | A100, 80 or 40 GB | Lower `--batch-size` and `--ig-chunk`. For `train`, 40 GB fits batch size 64 for ResNet50; use 32 for ViT-B/16 |
| `evaluate`, `nulls`, `nulls_bl7`, `controls`, `coverage`, `n400`, `nodc`, `repeats`, `content_faithfulness`, `model_quality`, `random_logit_noise`, `validate_explainers` (scoring) | 20 GB MIG slice | Max-Sensitivity is the only metric that needs much memory. Measured peak at the jobs' `--ig-chunk 2`: 5.4 GB for ResNet50, 7.9 GB for ViT-B/16; at `--ig-chunk 1`: 2.8 and 4.0 GB |
| `paper_cpu`, `content_nulls`, `seeds_localisation`, `verdicts`, `carrotweeds_build`, `package_check` | CPU | – |

Both options are set on the `python` lines inside each job file.

### Recomputing the verdicts (CPU only, minutes)

The per-image scores are in `results/controls/`, so the test can be rerun without a GPU and
without the stored attributions:

```bash
python src/admissibility.py                       # results/metric_admissibility.csv
python src/admissibility.py --resolution bl7
python src/admissibility.py --with-coverage       # results/metric_admissibility_all.csv
python src/verdict_table.py                       # results/metric_verdicts{,_summary}.csv
python src/seed_verdicts.py                       # results/seed_verdicts.csv
python src/figures_paper.py fig_verdicts fig_overview   # Figs. 4 and 3 into paper/figures/
git status --short results/ paper/                # empty: every verdict and both figures reproduced
python -m pytest tests/ -q                        # or: sbatch src/slurm/verdicts.sbatch test
```

Without the datasets and the 85 GB of stored attributions, the tests that need them are skipped.
So are the tests that pin sentences of the paper, whose sources are not part of this repository;
the counts they pin are checked against `results/` before the skip. Figs. 1 and 2 show test
images and their saliency maps, so `src/figures_paper.py` draws them only with the datasets and
the stored attributions (step 5 below).

### Reproducing from the raw data

```bash
# 1. Datasets. DeepWeeds needs a Kaggle API token at ~/.kaggle/kaggle.json.
python src/download_data.py --dataset both            # PlantVillage and DeepWeeds
python src/build_plantseg.py
python src/build_bracol.py                            # see src/recover_bracol.py if the archive is broken
# CarrotWeeds: the 35 GB archive, see the docstring of src/build_carrotweeds.py
sbatch src/slurm/carrotweeds_build.sbatch data && sbatch src/slurm/carrotweeds_build.sbatch build

# 2. Train, explain and score PlantVillage and DeepWeeds (4-task arrays: dataset x architecture)
sbatch src/slurm/train.sbatch
sbatch src/slurm/explain.sbatch
sbatch src/slurm/evaluate.sbatch
sbatch src/slurm/nulls.sbatch && sbatch src/slurm/nulls_bl7.sbatch
sbatch src/slurm/controls.sbatch

# 3. The other three datasets, each from training to null maps
sbatch src/slurm/plantseg.sbatch
sbatch src/slurm/bracol.sbatch && sbatch src/slurm/bracol_vit.sbatch
sbatch src/slurm/carrotweeds.sbatch

# 4. The remaining metrics and checks, each an array over the ten models
sbatch src/slurm/coverage.sbatch                      # axiomatic and randomisation
#   complexity is CPU-only and runs once per model:
#   sbatch src/slurm/verdicts.sbatch run src/experiment_quantus_coverage.py \
#          --dataset DATASET --arch ARCH --category complexity
sbatch src/slurm/paper_cpu.sbatch                     # Quantus localisation and the correction
sbatch src/slurm/content_nulls.sbatch explain && sbatch src/slurm/content_nulls.sbatch score
sbatch src/slurm/content_faithfulness.sbatch
sbatch src/slurm/random_logit_noise.sbatch
sbatch src/slurm/model_quality.sbatch
sbatch src/slurm/repeats.sbatch && sbatch src/slurm/n400.sbatch
sbatch src/slurm/nodc.sbatch && sbatch src/slurm/nodc.sbatch carrotweeds   # BRACOL and CarrotWeeds ViT
sbatch src/slurm/seeds.sbatch && sbatch src/slurm/seeds_nulltest.sbatch
sbatch src/slurm/seeds_localisation.sbatch && sbatch src/slurm/seeds_fixedsplit.sbatch
sbatch src/slurm/validate_explainers.sbatch           # our two ViT explainers vs reference code;
                                                      # needs: pip install grad-cam==1.5.4

# 5. The verdicts (previous section), then the paper's figures into paper/figures/
sbatch src/slurm/verdicts.sbatch figures
```

The trained models are not distributed; step 2 and step 3 train them again. Training is seeded
(`--seed 42`; the stability check uses 43 and 44), but GPU training is not bit-exact, so retrained
models give close but not identical scores. The verdicts in the paper can always be recomputed
exactly from the shipped per-image scores (previous section). The 70/15/15 splits of
PlantVillage, DeepWeeds and BRACOL come from `src/datasets.py` with seed 42;
PlantSeg uses its official split and CarrotWeeds a split grouped by photograph.
`PARAMETERS.md` lists every training, method and metric setting. Three Quantus metrics are
not seeded and drift between identical runs, so a rerun reproduces their scores only up to that
drift. The verdicts carry the drift through the repeated-run check (`metric_verdicts_repeats.csv`).

## Datasets

None of the datasets is redistributed here. `src/download_data.py` and the `src/build_*.py`
scripts fetch them from their sources. Check each licence there before use.

| Dataset | Source | Licence |
|---|---|---|
| PlantVillage | <https://github.com/spMohanty/PlantVillage-Dataset> | see the source |
| DeepWeeds | Kaggle mirror `imsparsh/deepweeds` of Olsen et al. 2019 | see the source |
| PlantSeg | <https://zenodo.org/records/14935094> | CC BY 4.0 |
| BRACOL | <https://data.mendeley.com/datasets/yy2k5y8mxg/1> | CC BY 4.0 |
| CarrotWeeds | <https://zenodo.org/records/22875347> | CC BY 4.0 |

## Citation and licence

[CITATION.cff](CITATION.cff) gives the software and the paper; GitHub shows it under "Cite this
repository". The code is MIT licensed ([LICENSE](LICENSE)).
