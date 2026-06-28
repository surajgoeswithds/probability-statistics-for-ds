# Probability & Statistics for Data Science

Core statistical concepts implemented in Python — built as part of a structured data science sprint.

## Topics Covered

### Probability Distributions
- **Uniform Distribution** — equal probability outcomes, 
  real-world: crypto seed phrases
- **Binomial Distribution** — fixed trials, binary outcomes (coin toss model)
- **Normal / Gaussian Distribution** — bell curve, 68-95-99.7 rule
- **Central Limit Theorem (CLT)** — simulation proving sample means 
  converge to normal regardless of population shape

## CLT Simulation
Exponential distribution (heavily skewed) as population.
10,000 samples of size 40 drawn → sample means plotted.
Result: skewed population on left, bell curve on right — CLT in action.

## Libraries Used
- `numpy` — random sampling, array operations (`np.random.exponential`, `np.mean`)
- `matplotlib` — distribution visualization
- `scipy.stats` — `binom.pmf`, `norm.pdf`

## Key Concepts

| Concept | One-line Summary |
|---|---|
| Uniform Distribution | Every outcome equally likely |
| Binomial Distribution | Count of successes in n independent trials |
| Normal Distribution | Symmetric bell curve — mean = median = mode |
| CLT | Sample means → normal as sample size grows (n≥30) |
| 68-95-99.7 Rule | ±1σ=68%, ±2σ=95%, ±3σ=99.7% of data |

## Why This Matters for ML
- Normal distribution underlies Linear Regression assumptions
- Binomial distribution → Logistic Regression foundations
- CLT justifies using sample statistics to estimate population parameters
- Naive Bayes classifier builds directly on Bayes Theorem