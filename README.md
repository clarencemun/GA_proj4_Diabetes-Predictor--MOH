# Screening for diabetes from a health questionnaire

A model that estimates, from sixteen questions a person can answer about themselves, how likely it is that they have diabetes. It comes with a small web app, a test suite, and an honest account of what it can and cannot do.

![The app showing a result](docs/app_screenshot.png)

This began in 2024 as a group project for General Assembly's Data Science Immersive, framed as a tool for Singapore's Ministry of Health. This is a ground-up rebuild. [What changed](#what-changed-from-the-original) lists the problems found in the original and how each was fixed; the original is kept in [`archive/original_2024/`](archive/original_2024/NOTE.md).

## Results

On 50,736 held-out respondents the model never saw:

| | |
|---|---|
| ROC-AUC | **0.820** (95% CI 0.816-0.825) |
| Sensitivity at the screening threshold | **79.6%** of people with diabetes are flagged |
| Specificity | **69.1%** of people without diabetes are cleared |
| Precision | **29.5%** of people flagged have diabetes |
| Negative predictive value | **95.4%** of people cleared do not |
| Calibration | mean predicted 14.0%, observed 13.9% |

Put plainly: the tool flags 38% of people, and those people include four in five of everyone with diabetes. It is a filter for deciding who should be offered a blood test, not a diagnosis.

The full numbers, with figures, are in [`reports/model_report.md`](reports/model_report.md), which the training script regenerates on every run.

### Three findings worth knowing

**1. A simple model is enough.** Logistic regression (AUC 0.820) is within 0.004 of gradient-boosted trees (0.824), and both clearly beat a pen-and-paper points score in the style of the American Diabetes Association's risk test (0.757). The rule was set before looking: use the simpler model unless the complex one wins by 0.01. So the deployed model is one whose every answer has a readable effect.

![ROC curves](reports/figures/roc.png)

**2. Low precision is a property of the population, not a flaw in the model.** At the same sensitivity and specificity, precision is 72% when half the people screened have diabetes and 29% when one in seven do. Any screening test for an uncommon condition behaves this way.

![Precision against prevalence](reports/figures/prevalence.png)

**3. One threshold does not serve every group equally.** Among adults under 45 the threshold catches only 44% of cases, against 84% among those 65 and over. Younger people with diabetes look, on a questionnaire, much like younger people without it. Since young working adults were the audience the original project had in mind, this is the result that most limits the tool.

![Sensitivity and specificity by group](reports/figures/subgroups.png)

## What it is, and is not

- **It detects existing diabetes, not future risk.** The data is a one-off survey. The model learns who *has been told they have* diabetes; nothing here observes anyone developing it.
- **It is trained on Americans.** The data is the CDC's 2015 Behavioral Risk Factor Surveillance System survey: 253,680 US adults. It has not been validated on anyone in Singapore. Diet, healthcare and body composition differ; for one, Singapore uses lower BMI cut-offs for Asian adults, so the model probably understates the effect of BMI there.
- **"Diabetes" means diagnosed diabetes.** Respondents with prediabetes are counted as *not* diabetic, despite the dataset's description saying otherwise (see the [EDA notebook](notebooks/01_eda.ipynb)).
- **Everything is self-reported.** "High blood pressure" means "a doctor has told me so".
- **It is a portfolio project, not a medical device.**

Making this useful in Singapore would need local data with measured outcomes (for example the National Population Health Survey linked to HbA1c results), follow-up over time to predict onset rather than detect existing disease, and validation across ethnic groups.

## How it works

**Data.** One stratified split into 60% train, 20% validation and 20% test. Models are fitted on train, the model and threshold are chosen on validation, and test is used once.

**Features.** Sixteen self-reportable answers: age band, sex, BMI, self-rated health, diagnosed high blood pressure and cholesterol, history of stroke and heart disease, difficulty walking, days of poor physical and mental health, and five habits. Five columns in the dataset are deliberately left out:

- *Income and education.* A public tool should not score people on them. Leaving them out costs 0.003 AUC. They are still used to audit the model (finding 3).
- *Healthcare coverage, cost barriers and cholesterol checks.* These describe access to US healthcare. Cholesterol checks also run backwards: people get checked *because* they are diabetic.

**Model.** Logistic regression with a spline for BMI and a separate level for each age band, trained at the real 14% prevalence so its probabilities need no correction.

**Threshold.** Set on the validation set to catch 80% of cases, which lands at a predicted probability of 12.5%.

**Explanations.** The app shows which answers moved a person's estimate, by comparing each one with a typical respondent's. Because the model is additive, these contributions are exact.

## Run it

```bash
pip install -e ".[dev]"
```

```bash
streamlit run app/app.py
```

```bash
python -m diabetes_risk.train
```

```bash
pytest
```

Training takes about fifteen seconds and rewrites the model, `reports/metrics.json`, the figures and the report. Python 3.10 or later; the saved model was built with Python 3.13 and scikit-learn 1.10.0, which is pinned.

To deploy the app on Streamlit Community Cloud, point it at `app/app.py`; it installs from `requirements.txt`.

## Layout

```
app/app.py                  Streamlit app
src/diabetes_risk/
  features.py               the feature schema, shared by training and the app
  data.py                   loading and splitting
  model.py                  model definitions, saved-model wrapper, explanations
  metrics.py                screening metrics, calibration, bootstrap intervals
  baseline_score.py         the points-score benchmark
  plots.py                  report figures
  train.py                  the pipeline: fit, select, evaluate, save
models/                     the fitted model
reports/                    generated report, metrics and figures
notebooks/01_eda.ipynb      exploring the data
tests/                      40 tests, including the app's behaviour
data/                       the survey extract and the CDC codebook
archive/original_2024/      the project as first submitted
```

## What changed from the original

| Problem in the original | What this version does |
|---|---|
| The app always scored a BMI of 22.5, whatever was entered | BMI is computed from height and weight and passed to the model; a test checks that weight changes the estimate |
| The app sent age in years (21-85) and its own income codes to a model trained on survey codes (1-13, 1-8) | One schema module encodes answers for both training and the app, and rejects out-of-range values |
| The app only ran on one laptop (absolute paths) | Relative paths, pinned dependencies, deployable as is |
| The "unseen" evaluation data contained about 80% of the diabetic respondents the model was trained on | A single train/validation/test split of the full dataset |
| Training on a 50/50 sample inflated predicted risk (mean 39% against a true 14%) | Trained at the real prevalence; calibration is reported and tested |
| The fall in precision from 72% to 30% was read as the model failing | Shown to be the effect of prevalence alone (finding 2) |
| A neural network was chosen from seven models on small differences at a default 0.5 cut-off, tuned on recall alone, using the test set | Two models, a selection rule fixed in advance, threshold chosen on validation data for a stated target |
| Features were dropped if weakly correlated with the target, which removed sex | Features chosen for what they mean; exclusions are explained |
| The target was described two contradictory ways | Checked against the data and stated once |
| A sugar-label scanner ("Sweet-Spot") shared the app | Removed. It was a separate idea that read only one label layout, and it diluted the project |

## Data and credits

- Data: [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) by Alex Teboul, derived from the CDC's BRFSS 2015. The CDC codebook is in `data/`.
- `data/diabetes_binary_5050split_...csv` is used only by the EDA notebook, to show how it relates to the full file.
- Benchmark score: after Bang et al., "Development and validation of a patient self-assessment score for diabetes risk", *Annals of Internal Medicine*, 2009. Two of its items (family history, gestational diabetes) are not in this dataset and are left out.
- Original 2024 project: Clarence Mun, Syahiran Rafi and Conrad Aw.
