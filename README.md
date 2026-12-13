# jmcm

`jmcm` fits joint mean-covariance models for longitudinal data using the
modified Cholesky decomposition (MCD): the covariance of a subject is
`Sigma_i = T_i D_i T_i'`, where `T_i` is unit lower triangular with the
generalised autoregressive parameters and `D_i` is diagonal with the
innovation variances. The three parameter blocks are modelled through
covariates `X` (mean), `Z` (log innovation variance) and `W` (time gaps, for
the autoregressive coefficients), and estimated jointly by maximum
likelihood.

It provides:
* estimation of the mean, innovation-variance and generalised
  auto-regressive parameters;
* Wald hypothesis tests for the significance of the parameters;
* model selection over polynomial orders of time;
* a bootstrap method that plots the estimated curves with confidence bands.

## Status of this version (0.2.0)

This is a **maintenance release of 0.1.5** with no public API change. It
fixes a statistics bug that made `wald_test()` report every
innovation-variance parameter as significant, corrects the BIC divisor used
by model selection, stops `boot_curve()` from drawing covariate columns as
powers of time, and removes a process-wide `warnings` filter that leaked out
of the line search. The estimation kernels were also vectorised, which makes
a fit on a 96-point panel about **8.6× faster** and the information matrices
about **30× faster**.

See [CHANGELOG.md](CHANGELOG.md) for the full list and for the measured
numbers. On identical data the parameter estimates agree with 0.1.5 to about
`3e-7` relative and `loglik` to `1e-12`; the two intended changes (`i_22` and
BIC) are the reason any difference exists at all.

## Installation

```
pip install jmcm
```

For development:

```
git clone <repository-url>
cd jmcm
pip install -e ".[test]"
pytest -q
```

## Usage

The following command computes the estimates of parameters for a joint mean-covariance model.
```python
from jmcm import JointModel
JM=JointModel(df, formula, poly_orders = (), optim_meth = 'default', model_select = False)
```

### Arguments
- **df**: The dataset of interest. It should be a 'pandas' DataFrame
- **formula**: A formula showing the response, subject id, design matrices. It is a string following the rules defined in R, for example, 'y|id|t~x1+x2|x1+x3'.
   - On the left hand side of '~', there are 3 headers of the data, partitioned by '|':

         - y: The response vector for all the subjects
         - id: The ID number which identifying different subjects
         - t: The vector of time, which constructs the polynomials for modelling the means, innovation variances, and generalised auto regressive parameters.
    - On the right hand side of '~', there are two parts partitioned by '|':

          - x1+x2: '+' joints two headers, which are the covariates for the mean. There can be more headers and operators. Package 'patsy' is used to achieve that.
          - x1+x3: Similar to the left part, except that they are for the innovation variances.
- **poly_orders**: A tuple of length 3. If the format is correct, it specifies the polynomial orders of time for the mean, innovation variance, and generalised auto regressive parameters. Otherwise the model selection procedures would be used.
- **optim_meth**: The optimisation algorithm used. There are 2 options:
   1. 'default': use profile likelihood estimation to update the 3 types of parameters.
   2. 'BFGS': use BFGS method to update all 3 parameters together.
If not specified, 'default' would be used
- **model_select**: True or False. To do model selection or not. If it is True, there are two situations according to poly_orders:
   1. poly_orderes is assigned with a tuple of length 3. Then a traverse under the given triple would be done to find the the triple with the smallest BIC values. And the model would be fitted based on the selected poly_orders
   2. poly_orders is not assigned or assigned in a incorrect format. Then the a profile based search would be done. And the model would be fitted based on the selected poly_orders.

The following commands print the values of MLEs, BICs, test statistics, p-values, and figures of curves.
```python
JM.summary()
JM.wald_test()
JM.boot_curve(num_boot)
```

### Arguments
- **num_boot**: The number of bootstrap samples. Note that a large number may cost much time to run

## A note on `t`

The polynomial parts of `X`, `Z` and `W` are built from `t` directly, so the
scale of `t` matters: `t` on `1..96` gives a condition number of about 4e6
for a cubic trend. Rescaling `t` to roughly `[0, 1]` is strongly recommended
(see e.g. `example/example.py`). Since 0.2.0 the linear solves use an SVD
least-squares path, which no longer fails on a badly scaled design, but the
estimates are still better conditioned after rescaling.

## Licence

MIT, Copyright (c) 2019 Xuerui Yang. This release keeps the original licence
and copyright notice; see [LICENSE.txt](LICENSE.txt).
