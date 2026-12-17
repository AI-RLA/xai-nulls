# Settings behind the paper

Every setting the paper's numbers rest on, with the file and line that sets it. Defaults of
Quantus 0.5.3, Captum and timm apply wherever nothing is listed. The paper points here for its
settings (Sect. 3) and its variants (Sect. 5.3).

## Models and training (`src/train.py`, `src/datasets.py`, `results/train_*.json`)

| Setting | Value |
|---|---|
| Backbones | timm `resnet50` and `vit_base_patch16_224`, ImageNet-pretrained, all layers fine-tuned |
| Optimiser | AdamW, learning rate 3e-4, weight decay at the PyTorch default |
| Schedule | cosine annealing over all epochs (`CosineAnnealingLR`, `T_max` = epochs) |
| Loss | cross-entropy |
| Checkpoint | the epoch with the best validation accuracy |
| Epochs / batch size | 15 / 64 for PlantVillage, DeepWeeds and CarrotWeeds; 30 / 32 for PlantSeg; 40 / 32 for BRACOL |
| Input | 224 × 224 pixels, ImageNet normalisation |
| Training augmentation | `RandomResizedCrop(224, scale=(0.8, 1.0))` and horizontal flip |
| Evaluation transform | resize to 255, centre crop to 224 |
| Splits | PlantVillage, DeepWeeds, BRACOL: seeded 70 / 15 / 15 random split (seed 42). PlantSeg: its official split. CarrotWeeds: split grouped by photograph, so that no photograph contributes images to two splits |
| Test order | PlantSeg and CarrotWeeds test sets are permuted with the seed before the evaluation sample is drawn |
| Seeds | main seed 42; further seeds 43 and 44. For PlantVillage, DeepWeeds and BRACOL the further seeds keep the seed-42 split (`train.py --split-seed 42`, runs t43/t44) |

DeepWeeds ships official folds (`labels/train_val_test_subset{0..4}.csv`). They are not used.

## XAI methods (`src/explain.py`)

| Method | Settings |
|---|---|
| Integrated Gradients | Captum, 32 steps, baseline zero in the normalised input space (the ImageNet mean colour); channels summed, sign kept |
| KernelSHAP | Captum, 200 samples, SLIC superpixels (50 segments, compactness 10) on the normalised image, baseline zero |
| LIME | Captum, 200 samples, same superpixels, exponential kernel on Euclidean distance with width 1000 |
| Grad-CAM, ResNet50 | Captum `LayerGradCam` on `layer4[-1]`, not rectified (Captum's default), bilinear upsampling from 7 × 7 |
| Grad-CAM, ViT-B/16 | own code on `blocks[-1].norm1`, class token dropped, gradients averaged over tokens, rectified, upsampled from 14 × 14; validated against pytorch-grad-cam 1.5.4. Rectification leaves the map empty on 72 % of the BRACOL and 52 % of the CarrotWeeds images |
| Attention Rollout, ViT-B/16 | head mean plus identity, rows renormalised, blocks multiplied in order, no discard ratio; class-token row over the patch tokens, upsampled from 14 × 14 |

## Null maps (`src/explain.py`, `src/prior_correction.py`)

| Null map | Definition |
|---|---|
| Constant | the same value everywhere |
| Uniform noise | U(0, 1) per pixel, seeded from the image data: from the batch of images for most metrics, from each image for Random Logit, which re-explains one image at a time |
| Centred Gaussian blob | σ = 20, 40, 56, 70 and 100 pixels on 224 × 224 |
| Mean Grad-CAM map | mean of the model's \|Grad-CAM\| maps, each normalised to unit mass, over held-out test images from index 100 on (up to 400; empty maps dropped). Disjoint from the faithfulness sample (images 0–99); overlaps localisation images 100–199. A pool from index 200 on changes no verdict (`results/dataset_mean_pool.csv`) |

Image-only maps (Sect. 6.3): Sobel edge magnitude; excess green max(2G − R − B, 0) on RGB values
in [0, 1], an unnormalised form of Woebbecke et al.'s 2g − r − b on chromatic coordinates; each
also band-limited to a 7 × 7 grid (area average to 7 × 7 cells of 32 × 32 pixels, then bilinear
upsampling, `src/explain.py` `band_limit`); and Grad-CAM of the same architecture with random
weights.

## Metrics (Quantus 0.5.3)

| Metric | Settings |
|---|---|
| Faithfulness Correlation | `nr_runs=50`, `subset_size=32`, perturbation baseline at its default ("black") |
| Pixel-Flipping | `features_in_step=1568` (32 steps), baseline default ("black") |
| Monotonicity Correlation | `nr_samples=10`, `features_in_step=1568`, baseline default ("uniform") |
| Max-Sensitivity | `nr_samples=5` |
| Sparseness, Complexity, Effective Complexity | defaults |
| The six localisation metrics | defaults, scored through Quantus's own `evaluate_instance` with its normalisation and absolute-value settings (`src/experiment_quantus_localisation.py`) |
| Completeness, Input Invariance, MPRT | minimal repairs, `src/experiment_quantus_coverage.py`. Completeness: exact floating-point equality replaced by the relative error, so its ten passes test the repair |

All metrics run with `return_aggregate=False`; per-image scores are averaged by the test.

The two complexity passes, Effective Complexity on BRACOL and CarrotWeeds ViT-B/16, are on the
two models whose transformer Grad-CAM map is often empty.

### Origin of each metric

The paper names the eighteen metrics and cites Quantus for them. The origins below are the
references that the Quantus 0.5.3 docstrings give.

| Category | Metric | Origin |
|---|---|---|
| Faithfulness | Faithfulness Correlation | Bhatt, Weller and Moura, IJCAI 2020, doi:10.24963/ijcai.2020/417 |
| Faithfulness | Pixel-Flipping | Bach et al., PLoS ONE 10(7), 2015, doi:10.1371/journal.pone.0130140 |
| Faithfulness | Monotonicity Correlation | Nguyen and Rodríguez Martínez, 2020, arXiv:2007.07584 |
| Localisation | Pointing Game | Zhang et al., IJCV 126, 2018 |
| Localisation | Attribution Localisation | Kohlbrenner et al., IJCNN 2020, doi:10.1109/IJCNN48605.2020.9206975 |
| Localisation | Top-K Intersection | Theiner, Müller-Budack and Ewerth, WACV 2022, doi:10.1109/WACV51458.2022.00154 |
| Localisation | Relevance Rank Accuracy, Relevance Mass Accuracy | Arras, Osman and Samek, Information Fusion 81, 2022 |
| Localisation | AUC | Fawcett, Pattern Recognition Letters 27(8), 2006, doi:10.1016/j.patrec.2005.10.010 |
| Robustness | Max-Sensitivity | Yeh et al., NeurIPS 2019 |
| Complexity | Sparseness | Chalasani et al., ICML 2020 |
| Complexity | Complexity | Bhatt, Weller and Moura, IJCAI 2020 |
| Complexity | Effective Complexity | Nguyen and Rodríguez Martínez, 2020 |
| Randomisation | Model Parameter Randomisation | Adebayo et al., NeurIPS 2018 |
| Randomisation | Random Logit | Sixt, Granz and Landgraf, ICML 2020 |
| Axiomatic | Completeness | Sundararajan, Taly and Yan, ICML 2017 |
| Axiomatic | Non-Sensitivity | Nguyen and Rodríguez Martínez, 2020 |
| Axiomatic | Input Invariance | Kindermans et al., in Explainable AI, LNCS 11700, 2019, doi:10.1007/978-3-030-28954-6_14 |

## Samples and empty maps

| Setting | Value |
|---|---|
| Faithfulness, robustness, complexity, axiomatic | 100 test images per model (images 0–99) |
| Localisation | 200 test images per model; BRACOL 44 annotated images |
| Randomisation | up to 50 images |
| Empty maps | faithfulness and robustness: a non-finite per-image score is dropped for that map only, and the test uses the images finite for both winning maps. Localisation: an image is dropped for every map when any map is all-zero there (`screen()`), which leaves 9 images in two BRACOL ViT-B/16 tests |

## Pass criterion (`src/verdict_table.py`, `src/admissibility.py`)

Best XAI method and best null map by mean score; paired bootstrap over images, 5,000 resamples,
95 % percentile interval. Pass: interval above zero. Null ahead: mean difference below zero;
separably if the interval lies below zero.

No multiple-comparison adjustment, and the choice of both maps is not repeated inside the
bootstrap. The Variants table below undoes each: Holm 21, Benjamini–Hochberg 28, selection
repeated in every resample 32.

## Variants of the 78 open tests (`results/robustness_table.csv`)

| Group | Variant | Passes of 78 |
|---|---|---|
| Published | as in the paper | 31 |
| Statistics | selection of both maps repeated inside every bootstrap resample (`src/gate_robustness.py`) | 32 |
| Statistics | sign-flip permutation test | 30 |
| Statistics | Holm adjustment | 21 |
| Statistics | Benjamini–Hochberg adjustment | 28 |
| Statistics | bootstrap over seeds and images together, three seeds (`src/seed_image_bootstrap.py`) | 30 |
| Metric implementation | Pointing Game ties at the maximum broken at random | 34 |
| Metric implementation | Relevance Mass Accuracy on absolute values | 30 |
| Metric implementation | both changes together | 33 |
| XAI method | transformer Grad-CAM without rectification | 32 |
| Null family | Pointing Game without the constant map | 35 |
| Null family | mean Grad-CAM map from unscored images | 31 |
| Null family | image-only maps added | 25 |
| Images | mean of three evaluations, faithfulness | 32 |
| Images | 400 instead of 100 images, faithfulness | 32 |
| Images | disjoint image samples | 18 verdicts change |
| Training seed | seeds 42, 43, 44 | 31, 27, 32 passes; 29 verdicts change |
| Metric implementation and XAI method | both localisation changes and the transformer Grad-CAM without rectification together | 33 |
| Images | without the two BRACOL ViT-B/16 tests on nine images | 30 of 76 |

On the two ViT-B/16 models with an often empty transformer Grad-CAM map, BRACOL and CarrotWeeds,
the transformer Grad-CAM is never the best XAI method in an open test. On the other three ViT-B/16
models it is the best XAI method in 7 open tests, 6 on PlantVillage and 1 on PlantSeg, and none of
them passes. On the Pointing Game, the constant map is ahead in 6 of the 8 shipped tests; without
the constant map, 4 of the 8 pass.

Stability: 18 of 30 faithfulness tests keep their verdict on three disjoint samples of up to 100
images, and 42 of 48 localisation tests on two halves of their images. Across the seeds 42, 43 and
44, which Sect. 5.3 reports, 12 of 30 and 37 of 48 keep it. These counts count three outcomes: pass,
null map ahead, real map ahead but not separably. A change between "null map ahead" and "separably ahead"
is not counted as a change.

## Toolkit version

All verdicts use Quantus 0.5.3. `src/slurm/quantus060.sbatch` runs the defect tripwires of
`tests/test_quantus_coverage.py` under Quantus 0.6.0: the Completeness, Input Invariance and MPRT
defects persist; 0.6.0 rewrote Non-Sensitivity and removed its defect.
