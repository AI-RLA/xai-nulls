# Terms used in the paper

The paper is *Can a Gaussian Blob Beat Real Saliency Maps?* (GIL 2027). It uses a few terms of its
own, and each term means one thing only. This list gathers them in the order the paper introduces
them. The paper uses American spelling and this repository uses British spelling, so
"localization" there is "localisation" here. Settings and numbers are in
[PARAMETERS.md](PARAMETERS.md).

## Maps

| Term | Meaning |
|---|---|
| saliency map | A map over the image's pixels that an XAI method produces to explain one prediction. Also called a real saliency map, to set it apart from null maps. |
| XAI method | One of the six methods that produce saliency maps: Integrated Gradients, KernelSHAP, LIME, Grad-CAM, Attention Rollout and the transformer Grad-CAM. |
| null map | A map that looks like a saliency map but is unrelated to the content of the image being explained. It cannot explain the model. The noise is seeded from the image data so that it is reproducible, and the mean Grad-CAM map depends on the model; every other null map is the same on every image. There are eight: the constant map, uniform noise, the centred Gaussian blob at five widths, and the mean Grad-CAM map. |
| constant map | A map with the same value at every pixel. |
| blob | A Gaussian centred in the image, with width σ = 20, 40, 56, 70 or 100 pixels. A blob without a width means that all five score alike. |
| mean Grad-CAM map | The mean of the model's Grad-CAM maps over held-out test images. It depends on the model but not on the image being explained. |
| null family | The null maps a metric can score: eight for the localisation metrics, Input Invariance and Completeness, and seven elsewhere. Most metrics refuse the constant map. |
| image-only map | A map computed from the image but not from the trained model: a Sobel edge map, a map of green pixels (the excess-green vegetation index max(2G − R − B, 0) on the raw colour values), each also reduced to a 7 × 7 grid, the resolution of the ResNet50 Grad-CAM, and Grad-CAM with random weights. It is used only after the correction, as a stronger competitor. |
| annotation | The region that a dataset marks in the image: a whole leaf, a plant's bounding box joined with any box of the same class in the image, a diseased region or a symptom. Localisation metrics compare maps with it. |
| coverage | The mean share of the image inside the annotation, from 3 % (BRACOL) to 60 % (PlantVillage). |

## Tests and verdicts

| Term | Meaning |
|---|---|
| metric | A Quantus evaluation metric. The paper tests eighteen, from all six Quantus categories. |
| model | One dataset–backbone pair, for example PlantVillage with ResNet50. There are ten. |
| test | One metric on one model. Twelve metrics on ten models and six localisation metrics on eight models give 168 tests. |
| null-map test | The procedure for one test, in five steps. 1. Draw a sample of held-out test images. 2. Score every map on every image. 3. Pick the XAI method and the null map with the best mean score. 4. Take the per-image difference of their scores, signed so that positive favours the XAI method. 5. Bootstrap that difference over the images for a 95 % interval. |
| verdict | The result of one test, read from where the interval lies relative to zero. |
| pass | The whole interval lies above zero: the best real saliency map beats every null map. Passing is necessary, not sufficient, for a metric to be trusted. |
| null map ahead | The mean difference is below zero: the best null map scores better than the best real saliency map. |
| separably | Said of a null map that is ahead when the whole interval also lies below zero. |
| real ahead, not separably | The mean difference is above zero, but the interval contains zero. |
| predetermined | A test whose verdict follows from the metric's definition before any image is scored. The null map must win on Max-Sensitivity, Input Invariance and the three complexity metrics, and must lose on the two randomisation metrics and Completeness. That makes 80 tests. |
| open | A test whose verdict has to be measured. These are the 78 faithfulness and localisation tests, and they carry the paper's result: the metrics pass 31 of them. |
| excluded | The ten Non-Sensitivity tests. In Quantus 0.5.3 it passes for a reason unrelated to the map. |
| shipped | A metric run with the toolkit's code and defaults, as a user obtains it. |
| defect | A place where the toolkit's code gives no usable score for the metric as defined: it stops, or its score cannot be met or is unrelated to the map. Four metrics have one in Quantus 0.5.3: Completeness, Input Invariance, MPRT and Non-Sensitivity. |
| repaired | Run with a minimal change that removes a defect. This applies to Completeness, Input Invariance and MPRT, marked (R) in Fig. 4. No open test uses a repaired metric. |
| shipped choice | A default that distorts localisation scores without being a defect: the Pointing Game counts any tie at the maximum as a hit, and Relevance Mass Accuracy is scored on signed values. |

## Correction and checks

| Term | Meaning |
|---|---|
| correction | Eq. 1 only: a localisation score minus the mean score that the same map obtains against the annotations of the other images. It is a leave-one-out permutation baseline adapted from gaze prediction. Every null map's mean corrected score is exactly zero. |
| adjustment | A multiple-comparison adjustment of the 78 open tests: Holm or Benjamini–Hochberg. It is never called a correction. |
| main seed, further seeds | Each model is trained with seed 42, the main seed, and again with seeds 43 and 44 on the same split. |
| variant | One changed choice of the evaluation, with all 78 open tests repeated: statistics, metric implementation, XAI method, null family, image sample or seed. [PARAMETERS.md](PARAMETERS.md) lists every variant with its count. |
| selection-aware bootstrap | The variant that repeats step 3, the choice of both maps, inside every bootstrap resample. 32 of 78 pass. |
| seed-and-image bootstrap | One verdict per test from all three seeds: each resample draws seeds, then images within each seed, and repeats the choice of both maps. 30 of 78 pass (`src/seed_image_bootstrap.py`). |
| stability | Whether a verdict stays the same across variants, image samples and seeds. The paper keeps "robustness" for the Quantus category. |
