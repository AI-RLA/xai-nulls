"""Metric names and score directions — deliberately dependency-free.

evaluate_faithfulness.py needs quantus (and therefore torch and a working CUDA library
path) to *construct* the metrics. Anything that merely needs to know what the metrics are
called and which direction is better — the verdict scripts — should import from here
instead, so reading a CSV does not require a GPU stack.

evaluate_faithfulness.py asserts its metric dicts match these names, so the two cannot
drift apart silently.
"""

POINT_METRIC_NAMES = (
    "faithfulness_correlation",
    "pixel_flipping",
    "monotonicity",
    "sparseness",
)

ROBUSTNESS_METRIC_NAMES = ("max_sensitivity",)

# Everything not listed is better when *lower*: pixel_flipping is the AUC of the
# flipping curve, max_sensitivity the magnitude of explanation change under perturbation.
HIGHER_IS_BETTER = frozenset({"faithfulness_correlation", "monotonicity", "sparseness"})


# --------------------------------------------------------------------------------------
# Coverage metrics (complexity, axiomatic, randomisation).
# --------------------------------------------------------------------------------------
# experiment_quantus_coverage.py asserts its output matches these names, the same way
# evaluate_faithfulness.py does for the five above. Metrics ending in `_repaired`, `_error` or
# `_dev` are this project's minimal fixes to a shipping metric that does not run; they are named
# apart so a repaired number can never be read as a toolkit default. See that script's docstring
# for what each repair changes and why.
CATEGORY_METRIC_NAMES = {
    "complexity": ("complexity", "effective_complexity"),
    "axiomatic": ("completeness", "completeness_error", "non_sensitivity",
                  "input_invariance", "input_invariance_repaired", "input_invariance_dev"),
    "randomisation": ("mprt", "mprt_repaired_last", "mprt_repaired_mean", "random_logit"),
}

COVERAGE_METRIC_NAMES = tuple(m for names in CATEGORY_METRIC_NAMES.values() for m in names)

# Which of the new metrics are better when *higher*. Everything else is lower-is-better:
#   complexity / effective_complexity  entropy and count of relevant features - concentration
#   completeness_error                 |sum(a) - (f(x) - f(x0))| / |f(x) - f(x0)|
#   non_sensitivity                    count of disagreements between zero-attribution and
#                                      zero-effect features
#   input_invariance_dev               max |a - a_shifted|
#   mprt_*                             Spearman r to the explanation from a randomised model; the
#                                      sanity check wants this near zero, so lower is better
#   random_logit                       SSIM between the map for the true class and for a random
#                                      other class; a class-sensitive explanation scores low
COVERAGE_HIGHER_IS_BETTER = frozenset({"completeness", "input_invariance",
                                       "input_invariance_repaired"})

# NOT folded into HIGHER_IS_BETTER. That frozenset covers the five faithfulness/robustness
# metrics, and tests/test_analysis_lib.py pins it to exactly those; widening it in place would make
# a consumer that only knows those five silently accept a metric it cannot interpret.
# Callers that score both sets take the union explicitly - see src/admissibility.py.
ALL_HIGHER_IS_BETTER = HIGHER_IS_BETTER | COVERAGE_HIGHER_IS_BETTER
