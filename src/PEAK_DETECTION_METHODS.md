# Peak Detection Methods: Technical Implementation Documentation

This document provides a comprehensive, mathematically rigorous description of the three peak detection methods implemented in this codebase: Bayesian inference, Expectation-Maximization mixture modeling, and Non-negative Matrix Factorization.

---

## Table of Contents

1. [Bayesian Peak Detection Method](#1-bayesian-peak-detection-method)
2. [Expectation-Maximization Mixture Model Method](#2-expectation-maximization-mixture-model-method)
3. [Non-negative Matrix Factorization Method](#3-non-negative-matrix-factorization-method)
4. [Mathematical Notations](#mathematical-notations)

---

## 1. Bayesian Peak Detection Method

### 1.1 Mathematical Framework

The Bayesian peak detection method formulates the problem as a hierarchical Bayesian inference task. Given observed spectral intensities **y** ∈ ℝⁿ at wavenumbers **x** ∈ ℝⁿ, we model the spectrum as:

```
y(x) = b(x; β) + s · Σₖ zₖ · pₖ(x; μₖ, fwhmₖ, Aₖ, ηₖ) + ε
```

where:
- **b(x; β)** is the background modeled using B-spline basis functions
- **s** is a global scale parameter (optional)
- **zₖ** ∈ {0,1} is a binary indicator for peak k's presence
- **pₖ(x; μₖ, fwhmₖ, Aₖ, ηₖ)** is the k-th peak's lineshape
- **ε** ~ Student-t(0, σ, ν) is the error term

#### 1.1.1 Peak Lineshapes

Three lineshape parameterizations are supported:

**Lorentzian (Pure):**
```
L(x; μ, fwhm, H) = H · (γ²) / ((x - μ)² + γ²)
```
where γ = fwhm/2, and H is the peak height.

**Gaussian:**
```
G(x; μ, fwhm, H) = H · exp(-0.5 · ((x - μ)/σ)²)
```
where σ = fwhm / (2√(2ln2)) is the standard deviation.

**Pseudo-Voigt (Convex Mixture):**
```
PV(x; μ, fwhm, H, η) = η · L(x; μ, fwhm, H) + (1-η) · G(x; μ, fwhm, H)
```
where η ∈ [0,1] is the Lorentzian fraction (shape parameter).

**Area Parameterization:**

Peaks are internally parameterized by their integrated area A rather than height H. The conversion for Lorentzian lineshapes is:
```
H = (2A) / (π · fwhm)
```

For pseudo-Voigt, the conversion uses a weighted combination:
```
H = η · H_L(A, fwhm) + (1-η) · H_G(A, fwhm)
```

where H_L and H_G are the Lorentzian and Gaussian height conversions respectively.

#### 1.1.2 Background Modeling

The background **b(x; β)** is modeled using cubic B-splines with a roughness penalty:

```
b(x; β) = Σⱼ βⱼ · Bⱼ(x)
```

where **Bⱼ(x)** are B-spline basis functions, and **β** ∈ ℝᴾ are coefficients with a roughness penalty prior:

```
p(β | τ) ∝ exp(-0.5 · τ · ||D²β||²)
```

Here, **D²** is a second-difference matrix enforcing smoothness, and τ is the penalty strength (default: 1000.0). The B-spline basis uses a clamped, uniform knot vector with n_internal knots (default: 8) and degree 3 (cubic).

#### 1.1.3 Likelihood Model

A robust Student-t likelihood is employed to handle outliers:

```
p(y | θ) = Πᵢ Student-t(yᵢ - ŷᵢ(xᵢ); 0, σ, ν)
```

with degrees of freedom ν = 5.0 (configurable via `t_nu`). The log-likelihood (up to constants) is:

```
log p(y | θ) = -0.5(ν+1) · Σᵢ log(1 + (rᵢ²)/(νσ²)) - n·log(σ)
```

where **r = y - ŷ** is the residual vector.

### 1.2 Prior Distributions

#### 1.2.1 Peak Center Prior

Peak centers **μₖ** follow truncated normal priors:

```
μₖ ~ TruncNormal(μ₀ₖ, σ²_μₖ, [μ_min, μ_max])
```

where:
- μ₀ₖ = 0.5(μ_min + μ_max) (centered in prior window)
- σ_μₖ = max((μ_max - μ_min)/4, 1.0) (standard deviation)
- The truncation bounds come from literature-informed prior windows

Log-prior (ignoring truncation normalization):
```
log p(μₖ) = -0.5((μₖ - μ₀ₖ)/σ_μₖ)² - log(σ_μₖ)
```

#### 1.2.2 FWHM Prior

Full-width at half-maximum parameters follow log-normal priors:

```
log(fwhmₖ) ~ Normal(log(f₀ₖ), σ²_fₖ)
```

where:
- f₀ₖ = 0.5(fwhm_min + fwhm_max)
- σ_fₖ = 0.25 (multiplicative uncertainty ~e^0.25 ≈ 1.28x)

Log-prior:
```
log p(fwhmₖ) = -0.5((log(fwhmₖ) - log(f₀ₖ))/σ_fₖ)² - log(σ_fₖ) - log(fwhmₖ)
```

The final term -log(fwhmₖ) is the Jacobian from the log transformation.

#### 1.2.3 Peak Area Prior

Peak areas **Aₖ** ≥ 0 follow half-Student-t distributions (heavier tails than half-normal):

```
Aₖ ~ Half-Student-t(scale, ν=3)
```

Log-prior:
```
log p(Aₖ) = -0.5(ν+1)log(1 + (Aₖ/scale)²/ν) - log(scale)
```

The scale parameter is adaptively set as:
```
scale = 0.5 · IQR(y) · fwhm_mean
```

where IQR(y) is the interquartile range of the intensity data.

#### 1.2.4 Peak Presence Indicator Prior

Binary presence indicators **zₖ** follow independent Bernoulli priors:

```
zₖ ~ Bernoulli(p_exist)
```

with default p_exist = 0.35 (prior belief that any given peak is present).

#### 1.2.5 Pseudo-Voigt Shape Parameter Prior

When using pseudo-Voigt lineshapes, the Lorentzian fraction **ηₖ** follows a Beta distribution:

```
ηₖ ~ Beta(a=2.0, b=2.0)
```

This symmetric prior centers around η=0.5 but allows flexibility toward pure Lorentzian (η→1) or pure Gaussian (η→0).

#### 1.2.6 Global Scale Prior

An optional global scale parameter **s** (if `use_global_scale=True`) follows a log-normal prior:

```
log(s) ~ Normal(0, 0.5²)
```

#### 1.2.7 Noise Scale Prior

The noise standard deviation **σ** is initialized using robust MAD from sidebands:

```
σ₀ = max(MAD(y_sidebands), 1e-6)
```

where sidebands are regions away from expected peaks (default: [410, 430] and [670, 690] cm⁻¹). The prior on σ is typically weak or updated via Gibbs sampling.

### 1.3 Posterior Distribution

The full posterior distribution combines all priors and the likelihood:

```
p(θ | y) ∝ p(y | θ) · p(β | τ) · p(σ) · p(s) · Πₖ [p(μₖ) · p(fwhmₖ) · p(Aₖ) · p(ηₖ) · p(zₖ)]
```

where θ = {β, σ, s, {μₖ, fwhmₖ, Aₖ, ηₖ, zₖ}ₖ}.

The log-posterior (used in MCMC) is:

```
log p(θ | y) = log p(y | θ) + log p(β | τ) + Σₖ[log p(μₖ) + log p(fwhmₖ) + log p(Aₖ) + log p(ηₖ) + log p(zₖ)] + constants
```

### 1.4 Markov Chain Monte Carlo Sampling

#### 1.4.1 Metropolis-Hastings Algorithm

The posterior is sampled using a Metropolis-Hastings (MH) random-walk proposal scheme. At each iteration:

1. **Propose new parameters** θ' from proposal distribution q(θ' | θ):
   - **σ'**: log-normal random walk: σ' = σ · exp(0.05 · ε₁), ε₁ ~ N(0,1)
   - **log(s')**: Gaussian random walk: log(s') = log(s) + 0.05 · ε₂
   - **β'**: Gaussian random walk: β' = β + 0.02 · ε₃
   - **μₖ'**: Gaussian random walk with truncation: μₖ' = clip(μₖ + 0.8 · ε₄, [μ_min, μ_max])
   - **fwhmₖ'**: Log-normal random walk: fwhmₖ' = clip(fwhmₖ · exp(0.10 · ε₅), [fwhm_min, fwhm_max])
   - **Aₖ'**: Log-normal random walk: Aₖ' = max(0, Aₖ · exp(0.15 · ε₆))
   - **ηₖ'**: Gaussian random walk with clipping: ηₖ' = clip(ηₖ + 0.05 · ε₇, [0, 1])
   - **zₖ'**: With probability 0.10, flip: zₖ' = 1 - zₖ

2. **Compute acceptance probability**:
   ```
   α = min(1, exp(log p(θ' | y) - log p(θ | y)))
   ```
   
   Numerically stabilized as:
   ```
   log_ratio = log p(θ' | y) - log p(θ | y)
   α = exp(clip(log_ratio, -50, 50))
   ```

3. **Accept or reject**: θ ← θ' with probability α, otherwise keep θ.

#### 1.4.2 Sampling Schedule

Default parameters (configurable):
- **n_iter**: Total iterations (default: 500 fast mode, 6000 normal mode)
- **burn_in**: Discard initial iterations (default: 200 fast, 3000 normal)
- **thin**: Store every k-th sample (default: 5)

#### 1.4.3 Convergence Diagnostics

Early stopping is implemented via parameter stability monitoring:

1. After **min_samples_for_convergence** (default: 50) samples, compare:
   - Recent window: last 50 samples
   - Earlier window: samples 50-100 iterations prior

2. For each peak parameter (μ, A):
   - Compute mean in recent vs. earlier window
   - Relative change: |μ_recent - μ_earlier| / |μ_recent|
   - If all parameters change < **convergence_threshold** (default: 0.01 = 1%), declare converged

3. Check convergence every **convergence_check_interval** (default: 25) samples

#### 1.4.4 Warm-Start Initialization

When `warm_start=True`, the engine can be initialized from previous fits:

1. If warm-start values provided, priors are recentered:
   ```
   μ₀ₖ = μ_warm
   σ_μₖ = max(prior_sigma_frac_mu · |μ_warm|, 1e-3)
   ```
   with default `prior_sigma_frac_mu = 0.02` (2% relative uncertainty).

2. Burn-in can be reduced via `burnin_override` (default: 500 iterations).

### 1.5 Posterior Summarization

After sampling, posterior summaries are computed:

**Peak presence probability:**
```
P(zₖ = 1 | y) = (1/|S|) · Σ_{s∈S} zₖ^(s)
```

where S is the set of post-burn-in, thinned samples.

**Posterior medians** (robust point estimates):
- **μ̂ₖ** = median({μₖ^(s) : zₖ^(s) = 1})
- **fwhm̂ₖ** = median({fwhmₖ^(s) : zₖ^(s) = 1})
- **Âₖ** = median({Aₖ^(s) : zₖ^(s) = 1})

**95% Credible Intervals** (equal-tailed):
- μₖ_CI95 = [percentile(2.5), percentile(97.5)]
- Similar for fwhmₖ and Aₖ

**Peak confidence** (reported): P(zₖ = 1 | y) ∈ [0, 1]

### 1.6 Two-Stage Detection (Optional)

For computational efficiency, a two-stage approach can be enabled:

**Stage 1: Fast Screening**
- Use `scipy.signal.find_peaks` with adaptive thresholds
- Identify candidate regions (±15 data points around detected maxima)
- Filters out obviously peak-free regions

**Stage 2: Targeted Bayesian Analysis**
- Run full Bayesian MCMC only on candidate regions
- Reduced iterations (n_iter/2) for smaller windows
- Simplified background model (no background)

This yields 3-5x speedup with minimal accuracy loss.

### 1.7 Vectorized Implementation

The forward model uses batch operations for efficiency:

```python
# For K peaks simultaneously:
mus = np.array([μ₁, ..., μₖ])  # (K,)
fwhms = np.array([fwhm₁, ..., fwhmₖ])  # (K,)
H = np.array([H₁, ..., Hₖ])  # (K,)
etas = np.array([η₁, ..., ηₖ])  # (K,)

# Vectorized pseudo-Voigt evaluation (for pseudo-Voigt):
peaks_matrix = pseudo_voigt_height_batch(x, mus, fwhms, H, etas)  # (K, n)
y_peaks = s · peaks_matrix.sum(axis=0)  # (n,)
```

This avoids Python loops in the likelihood evaluation hot path.

---

## 2. Expectation-Maximization Mixture Model Method

### 2.1 Mathematical Framework

The EM method treats the spectrum as a mixture of K peak components plus background:

```
y(x) = Σₖ cₖ(x; μₖ, fwhmₖ, Hₖ) + b + ε
```

where:
- **cₖ(x; μₖ, fwhmₖ, Hₖ)** is the k-th peak component (Lorentzian or Gaussian)
- **b** is a constant background (optional)
- **ε** ~ N(0, σ²) is Gaussian noise

Each component **cₖ** uses height-parameterized lineshapes:
- **Lorentzian**: cₖ(x) = Hₖ · (γ²) / ((x - μₖ)² + γ²), where γ = fwhmₖ/2
- **Gaussian**: cₖ(x) = Hₖ · exp(-0.5((x - μₖ)/σ)²), where σ = fwhmₖ / (2√(2ln2))

### 2.2 Expectation-Maximization Algorithm

The EM algorithm maximizes the incomplete-data likelihood by alternating between E- and M-steps.

#### 2.2.1 E-Step: Responsibility Computation

The E-step computes soft responsibilities **rᵢₖ**, representing the probability that data point **yᵢ** belongs to component **k**:

```
rᵢₖ = cₖ(xᵢ; μₖ, fwhmₖ, Hₖ) / (Σⱼ cⱼ(xᵢ; μⱼ, fwhmⱼ, Hⱼ) + ε)
```

where ε = 1e-9 prevents division by zero. In matrix form:

```
R = C / (C.sum(axis=1, keepdims=True) + ε)  # (n, K)
```

where **C** ∈ ℝⁿˣᴷ has entries **Cᵢₖ = cₖ(xᵢ)**.

**Implementation note**: Only positive contributions are considered:
```python
contrib = np.maximum(yhat_components, 0.0)
r = contrib / (contrib.sum(axis=1, keepdims=True) + resp_eps)
```

#### 2.2.2 M-Step: Parameter Updates

The M-step updates each component's parameters by solving a weighted least-squares problem, conditioned on other components:

For component **k**, the target residual is:
```
rₖ = y - Σ_{j≠k} cⱼ(x; μⱼ, fwhmⱼ, Hⱼ) - b
```

We minimize the weighted residual sum of squares:
```
Qₖ(μₖ, fwhmₖ, Hₖ) = Σᵢ rᵢₖ · (rₖᵢ - cₖ(xᵢ; μₖ, fwhmₖ, Hₖ))²
```

Subject to prior bounds:
- μₖ ∈ [center_min, center_max]
- fwhmₖ ∈ [max(fwhm_min, 2.0), fwhm_max]
- Hₖ ≥ 0

**Optimization**: Solved using `scipy.optimize.least_squares` with:
- Method: Trust Region Reflective (TRF)
- Bounds: (lb_k, ub_k)
- Tolerance: xtol=1e-9, ftol=1e-9, gtol=1e-9
- Max function evaluations: 5000

The residual function passed to the optimizer:
```python
def resid(vec):
    mu_k, fwhm_k, H_k = vec
    target = y - (yhat - contrib[:,k])  # Remove component k
    pred_k = component(x, mu_k, fwhm_k, H_k, shape)
    w = r[:,k]  # responsibilities
    return np.sqrt(np.maximum(w, 0.0)) * (target - pred_k)
```

#### 2.2.3 Background Estimation

If `background=None`, the background is re-estimated each iteration as the non-negative median residual:

```
b = max(0, median(y - Σₖ cₖ(x; μₖ, fwhmₖ, Hₖ)))
```

This provides a robust baseline estimate.

#### 2.2.4 Initialization

**Peak centers**: Initialized to window midpoints:
```
μ₀ₖ = 0.5 · (center_min + center_max)
```

Optionally refined (`refine_seeds=True`) using local maxima within prior windows:
```
μ₀ₖ = argmax_{x ∈ [center_min, center_max]} y(x)
```

**FWHM**: Initialized to window midpoints:
```
fwhm₀ₖ = max(0.5 · (fwhm_min + fwhm_max), 1e-3)
```

**Heights**: Initialized to share the maximum intensity:
```
H₀ₖ = max(y) / K
```

This prevents all peaks from starting at zero.

#### 2.2.5 Convergence Criterion

The algorithm terminates when the relative improvement in mean squared error falls below tolerance:

```
rel_improve = (MSE_old - MSE_new) / (|MSE_old| + ε) < tol
```

Default: `tol = 1e-4`, `max_iter = 50`.

### 2.3 Peak Presence Detection

After EM convergence, peaks are declared present if their height exceeds a noise-relative threshold:

```
presentₖ = Hₖ > α · σ
```

where:
- **σ** = MAD(residuals) = 1.4826 · median(|rᵢ - median(r)|)
- **α** = 3.0 (default `present_alpha`)

If `presentₖ = False`, all peak parameters are set to 0.

### 2.4 Confidence Computation

Confidence is computed from local signal-to-noise ratio (SNR):

1. **Reconstruct peak component** at its center:
   ```
   peak_height = cₖ(μₖ; μₖ, fwhmₖ, Hₖ) = Hₖ
   ```

2. **Compute local noise standard deviation**:
   ```
   mask = (w ≥ μₖ - snr_window) & (w ≤ μₖ + snr_window)
   local_std = std(residuals[mask])
   ```
   Default: `snr_window = 15.0` cm⁻¹

3. **SNR**:
   ```
   SNRₖ = peak_height / (local_std + ε)
   ```

4. **Logistic transformation**:
   ```
   confidenceₖ = 1 / (1 + exp(-β · (SNRₖ - s₀)))
   ```
   
   Default: β = 1.5, s₀ = 3.0

5. **Zero out if not present**:
   ```
   confidenceₖ = 0.0 if not presentₖ else confidenceₖ
   ```

This yields confidence ∈ [0, 1], with values near 1 for high-SNR peaks.

---

## 3. Non-negative Matrix Factorization Method

### 3.1 Mathematical Framework

The NMF method decomposes a collection of spectra into non-negative basis components:

```
X ≈ W · H
```

where:
- **X** ∈ ℝⁿˣᵐ is the data matrix (n spectra, m wavenumber bins)
- **W** ∈ ℝⁿˣʳ is the coefficient matrix (n spectra, r components)
- **H** ∈ ℝʳˣᵐ is the component matrix (r components, m bins)

**Constraints**: W ≥ 0, H ≥ 0 (element-wise non-negativity)

For peak detection, we interpret columns of **H** as peak "end-member" spectra, and entries of **W** as their abundances in each input spectrum.

### 3.2 Model Training

#### 3.2.1 Data Preprocessing

Before fitting NMF, spectra undergo:

1. **Standard preprocessing**: despiking, Savitzky-Golay smoothing, ALS baseline removal
2. **Wavenumber clipping**: retain only region of interest (e.g., 400-700 cm⁻¹ for A1g)
3. **Resampling**: interpolate to uniform grid (e.g., 512 points) using linear interpolation
4. **Shift-and-scale normalization**:
   - Shift: s = max(0, -min(spectrum)) (ensures non-negativity)
   - Scale: c = percentile(shifted, 95) (robust to outliers)
   - Normalized: x_normalized = (x + s) / c

This yields **X** ∈ ℝⁿˣᵐ with all entries ≥ 0.

#### 3.2.2 NMF Optimization

NMF is solved using the coordinate descent (CD) solver from scikit-learn:

```python
nmf = NMF(
    n_components=r,
    init="nndsvda",  # Non-negative double SVD
    solver="cd",     # Coordinate descent
    max_iter=400,
    random_state=0
)
W = nmf.fit_transform(X)
H = nmf.components_  # Shape: (r, m)
```

**Algorithm**: Alternating non-negative least squares (ANLS):

1. **Initialize**: H using non-negative double SVD
2. **Alternate**:
   - Fix H, solve: min_{W≥0} ||X - WH||²_F
   - Fix W, solve: min_{H≥0} ||X - WH||²_F

3. **Convergence**: When relative change in reconstruction error < 1e-4 or max_iter reached

**Reconstruction error**:
```
err = ||X - WH||²_F / (n · m)
```

#### 3.2.3 Component-to-Peak Mapping

After fitting, components **H** must be assigned to physical peaks. The mapping algorithm:

1. **Score each component** against each prior window:
   ```python
   def score(component, window_mask):
       in_window = component[window_mask]
       peak_height = max(in_window)
       area = trapz(in_window, axis[window_mask])
       return peak_height + 0.1 * area
   ```

2. **Greedy assignment**: For each prior (in order):
   - Find unassigned component with highest score in that prior's window
   - Assign: mapping[comp_idx] = prior.name

3. **Background assignment**: Among remaining unassigned components:
   - Compute "edge energy": energy outside all peak windows
   - Compute smoothness penalty: sum(|diff(component)|)
   - Background score = edge_energy - 0.01 · smoothness
   - Assign highest-scoring component as `"__background__"`

4. **Peak center computation**: For each mapped component:
   ```python
   mask = (axis >= prior.center_min) & (axis <= prior.center_max)
   center = axis[mask][argmax(component[mask])]
   ```

#### 3.2.4 Coefficient Statistics

Coefficient percentiles are computed for presence thresholding:

```python
percentiles = percentile(W, [20, 50, 80], axis=0)  # (3, r)
```

The 20th percentile per component is used as a default presence threshold.

### 3.3 Peak Detection (Inference)

#### 3.3.1 Spectrum Projection

Given a new spectrum **x** ∈ ℝᵐ:

1. **Preprocess and normalize** (same as training):
   ```
   x_processed = preprocess(x)
   x_resampled = interp(w_axis_train, w_axis_input, x_processed)
   x_shifted = x_resampled + shift
   x_scaled = x_shifted / scale
   x_normalized = clip(x_scaled, 0, ∞)
   ```

2. **Project onto components**:

   **For NMF** (non-negative least squares):
   ```
   min_{w≥0} ||x_normalized - w·H||²
   ```
   Solved via `scipy.optimize.nnls(H.T, x_normalized)`.

   **For PCA** (if artifacts use PCA instead):
   ```
   x_centered = x_normalized - mean_vector
   w = x_centered @ H.T  # H is PCA components matrix
   ```

#### 3.3.2 Peak Parameter Extraction

For each prior **k** with assigned component index **j**:

1. **Coefficient value**: wⱼ (NMF) or |wⱼ| (PCA)

2. **Presence detection**:
   ```
   presentₖ = wⱼ > τₖ
   ```
   where:
   - τₖ = coef_percentiles[j, 0] (20th percentile) by default
   - Or user-provided threshold

3. **Reconstruct peak profile**:
   ```
   profile = wⱼ · H[j, :]  # For NMF
   profile = wⱼ · abs(H[j, :])  # For PCA (signed → non-negative)
   ```

4. **Peak center**:
   - If cached center exists, use it
   - Otherwise: find argmax within prior window
   ```
   mask = (axis >= prior.center_min) & (axis <= prior.center_max)
   center = axis[mask][argmax(profile[mask])]
   ```

5. **Peak height**:
   - If `height_rescale=True` (default):
     ```
     height = profile[center_idx] · scale - shift
     ```
     This converts back to original intensity units.
   - Otherwise: use normalized height

6. **FWHM estimation**:
   ```
   peak_height = profile[center_idx] · scale
   half_height = peak_height / 2
   
   # Find left crossing
   left_idx = center_idx
   while left_idx > 0 and profile[left_idx] ≥ half_height:
       left_idx -= 1
   # Linear interpolation at crossing
   frac = (half_height - profile[left_idx]) / (profile[left_idx+1] - profile[left_idx])
   left_wavenumber = axis[left_idx] + frac · (axis[left_idx+1] - axis[left_idx])
   
   # Similar for right crossing
   fwhm = right_wavenumber - left_wavenumber
   ```

#### 3.3.3 Confidence Computation

Confidence is computed from normalized coefficient energy:

```
normalized_energy = |wⱼ| / (Σᵢ |wᵢ| + ε)
confidence = 1 / (1 + exp(-β · (normalized_energy - s₀)))
```

Default: β = 8.0, s₀ = 0.05

This yields high confidence (near 1) when component **j** dominates the decomposition, and low confidence (near 0) when it's negligible.

### 3.4 PCA Variant

When `method="pca"` instead of `method="nmf"`:

1. **Decomposition**: X = Z · H + mean_vector
   - **Z** ∈ ℝⁿˣʳ: principal component scores
   - **H** ∈ ℝʳˣᵐ: principal component loadings (orthonormal)
   - **mean_vector**: empirical mean spectrum

2. **Projection**: w = (x_normalized - mean_vector) @ H.T

3. **Presence**: Use |wⱼ| (absolute value) since PCA coefficients can be negative

4. **Reconstruction**: profile = |wⱼ| · abs(H[j, :])

PCA allows negative coefficients but we project to non-negative profiles for physical interpretation.

---

## Mathematical Notations

**Scalars**: italic lowercase (e.g., μ, σ, A)

**Vectors**: bold lowercase (e.g., **y**, **β**, **x**)

**Matrices**: bold uppercase (e.g., **X**, **H**, **W**)

**Sets**: uppercase calligraphic (e.g., **S** = {samples})

**Indices**:
- **i** ∈ {1, ..., n}: data point index
- **k** ∈ {1, ..., K}: peak/component index
- **j** ∈ {1, ..., P}: basis function index

**Functions**:
- **cₖ(x; θₖ)**: k-th peak component evaluated at x with parameters θₖ
- **L(x; μ, fwhm, H)**: Lorentzian lineshape
- **G(x; μ, fwhm, H)**: Gaussian lineshape
- **PV(x; μ, fwhm, H, η)**: Pseudo-Voigt lineshape

**Distributions**:
- **N(μ, σ²)**: Normal distribution
- **TruncNormal(μ, σ², [a, b])**: Truncated normal
- **Student-t(μ, σ, ν)**: Student-t distribution
- **Half-Student-t(scale, ν)**: Half-Student-t (truncated at 0)
- **Beta(a, b)**: Beta distribution
- **Bernoulli(p)**: Bernoulli distribution

**Operators**:
- **||·||²_F**: Frobenius norm squared
- **clip(x, [a, b])**: Clip x to [a, b]
- **max(0, x)**: ReLU (non-negative projection)

---

## Implementation Files Reference

**Bayesian Method**:
- `src/bayes_peak/engine.py`: Main Bayesian engine
- `src/bayes_peak/priors.py`: Prior distributions
- `src/bayes_peak/lineshapes.py`: Lineshape functions
- `src/bayes_peak/sampler.py`: MCMC sampler
- `src/bayes_peak/background.py`: B-spline background
- `src/peak_detection_bayes.py`: Public API

**EM Method**:
- `src/em_mixture_model/fit.py`: EM algorithm
- `src/em_mixture_model/model.py`: Lineshape models
- `src/em_mixture_model/detect.py`: Detection interface

**NMF Method**:
- `src/nmf_pca/fit.py`: NMF/PCA training
- `src/nmf_pca/detect.py`: Detection interface
- `src/nmf_pca/mapping.py`: Component-to-peak mapping

---

**End of Documentation**



