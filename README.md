# Galton (1886): Do Sons Inherit Their Parents' Height?

Linear Regression trained with **Gradient Descent** (written from scratch), based on
**Francis Galton's 1886 study**, the study that gave "regression" its name.

**Research question:** Do the father's and mother's heights affect the son's height? By how much?

## Data
- `data/galton_families.csv`: Galton's original records (`GaltonFamilies`, R package *HistData*)
- **Used:** 481 sons (heights in inches). Daughters are left out because they are about
  5 inches shorter, which would confuse a model without a gender column.

## Method: Gradient Descent
`new value = old value − learning rate × gradient` (learning rate = 0.05)

1. Subtract the mean from each input (centering) so the numbers stay small
2. Start with a = 0 and all slopes = 0
3. Predict, compute the error, compute the gradients, update. Repeat.
4. Stop when the gradients are ≈ 0, then convert back to real heights

## Example by Hand: 5 Families

| Father | Mother | Son |
|---|---|---|
| 64 | 64 | 68 |
| 66 | 67 | 67 |
| 68 | 64 | 67 |
| 70 | 69 | 70 |
| 72 | 67 | 71 |

**Step 1** (start at 0): gradients = −137.2 (a), −7.2 (father), −3.76 (mother)
→ a = 6.86, b_father = 0.36, b_mother = 0.188

The loss goes down until the gradients are ≈ 0 (left plot).
After ~100 steps: **son = 31.08 + 0.379 × father + 0.177 × mother** (R² = 0.64)

## Results: 481 Sons
![Results](results.png)

80% train / 20% test, plus 5-fold cross-validation

| Model | R² test | CV R² |
|---|---|---|
| Father | 0.178 | 0.139 |
| Mother | 0.090 | 0.088 |
| **Father + Mother** | **0.236** | **0.221** |

**Best model:** `son = 20.13 + 0.41 × father + 0.33 × mother`

- +1 inch father → son +0.41 inch; +1 inch mother → son +0.33 inch
- Both parents together work best
- Train R² ≈ test R² → no overfitting
- Father's slope < 1 → **regression to the mean** (Galton's discovery)

## Run
```bash
pip install -r requirements.txt
python galton.py
```

## References
- Galton, F. (1886). Regression Towards Mediocrity in Hereditary Stature.
  *Journal of the Anthropological Institute of Great Britain and Ireland*, 15, 246–263.
- Dataset: `GaltonFamilies`, R package *HistData* (Friendly, M.).
