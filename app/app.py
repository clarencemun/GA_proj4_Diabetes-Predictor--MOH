"""Streamlit front end for the diabetes screening model.

streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Lets the app run from a plain checkout (e.g. Streamlit Community Cloud)
# without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diabetes_risk.features import (  # noqa: E402
    AGE_BANDS,
    BMI_MAX,
    BMI_MIN,
    GENERAL_HEALTH,
    age_code_from_years,
    bmi_from_height_weight,
    make_input_row,
)
from diabetes_risk.model import RiskModel  # noqa: E402

st.set_page_config(page_title="Diabetes screening estimate", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model() -> RiskModel:
    return RiskModel.load()


def yes_no(label: str, key: str, help: str | None = None, default: str = "No") -> int:
    answer = st.radio(label, ["No", "Yes"], index=int(default == "Yes"), horizontal=True, key=key, help=help)
    return int(answer == "Yes")


def describe(feature: str, value: float) -> str:
    """A person's answer to one question, in words."""
    if feature == "Age":
        return f"Age {AGE_BANDS[int(value)]}"
    if feature == "BMI":
        return f"BMI {value:.1f}"
    if feature == "GenHlth":
        return f"General health: {GENERAL_HEALTH[int(value)].lower()}"
    if feature == "Sex":
        return "Male" if value else "Female"
    if feature in ("MentHlth", "PhysHlth"):
        kind = "mental" if feature == "MentHlth" else "physical"
        return f"{int(value)} days of poor {kind} health"
    phrases = {
        "HighBP": ("High blood pressure", "No high blood pressure"),
        "HighChol": ("High cholesterol", "No high cholesterol"),
        "Smoker": ("Has smoked 100+ cigarettes", "Has not smoked 100+ cigarettes"),
        "Stroke": ("Has had a stroke", "No stroke"),
        "HeartDiseaseorAttack": ("Heart disease or heart attack", "No heart disease"),
        "PhysActivity": ("Physically active", "Not physically active"),
        "Fruits": ("Eats fruit daily", "Does not eat fruit daily"),
        "Veggies": ("Eats vegetables daily", "Does not eat vegetables daily"),
        "HvyAlcoholConsump": ("Heavy drinker", "Not a heavy drinker"),
        "DiffWalk": ("Difficulty walking or climbing stairs", "No difficulty walking"),
    }
    return phrases[feature][0 if value else 1]


model = load_model()
metrics = model.meta["test_summary"]

st.title("Diabetes screening estimate")
st.write(
    "Answer a few questions about your health and habits to see how common diabetes is "
    "among survey respondents who gave similar answers."
)
st.warning(
    "This is a portfolio project, not a medical device. It was trained on a 2015 survey of "
    "**US** adults and has not been validated for Singapore or for clinical use. Only a blood "
    "test can diagnose diabetes.",
    icon="⚠️",
)

with st.form("answers"):
    st.subheader("About you")
    col1, col2 = st.columns(2)
    age_years = col1.number_input("Age (years)", min_value=18, max_value=110, value=40, step=1)
    sex = col2.radio("Sex", ["Female", "Male"], horizontal=True)
    col1, col2 = st.columns(2)
    height_cm = col1.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=168.0, step=0.5)
    weight_kg = col2.number_input("Weight (kg)", min_value=30.0, max_value=250.0, value=65.0, step=0.5)

    st.subheader("Your health")
    general_health = st.select_slider(
        "In general, how would you rate your health?",
        options=list(GENERAL_HEALTH.values())[::-1],
        value="Good",
    )
    col1, col2 = st.columns(2)
    with col1:
        high_bp = yes_no("Has a doctor told you that you have high blood pressure?", "highbp")
        stroke = yes_no("Have you ever had a stroke?", "stroke")
        diff_walk = yes_no("Do you have serious difficulty walking or climbing stairs?", "diffwalk")
    with col2:
        high_chol = yes_no("Has a doctor told you that you have high cholesterol?", "highchol")
        heart = yes_no("Have you ever had coronary heart disease or a heart attack?", "heart")
    phys_days = st.slider("In the past 30 days, on how many days was your physical health not good?", 0, 30, 0)
    ment_days = st.slider("In the past 30 days, on how many days was your mental health not good?", 0, 30, 0)

    st.subheader("Your habits")
    col1, col2 = st.columns(2)
    with col1:
        active = yes_no("Any exercise or physical activity in the past 30 days, outside work?", "active", default="Yes")
        fruits = yes_no("Do you eat fruit at least once a day?", "fruits", default="Yes")
        veggies = yes_no("Do you eat vegetables at least once a day?", "veggies", default="Yes")
    with col2:
        smoker = yes_no("Have you smoked at least 100 cigarettes (5 packs) in your life?", "smoker")
        alcohol = yes_no(
            "Do you drink heavily?",
            "alcohol",
            help="More than 14 drinks a week for men, or more than 7 for women.",
        )
    submitted = st.form_submit_button("Show my estimate", type="primary")

if submitted:
    bmi = bmi_from_height_weight(weight_kg, height_cm)
    codes = {v: k for k, v in GENERAL_HEALTH.items()}
    row = make_input_row(
        {
            "Age": age_code_from_years(int(age_years)),
            "BMI": bmi,
            "GenHlth": codes[general_health],
            "Sex": int(sex == "Male"),
            "HighBP": high_bp,
            "HighChol": high_chol,
            "Smoker": smoker,
            "Stroke": stroke,
            "HeartDiseaseorAttack": heart,
            "PhysActivity": active,
            "Fruits": fruits,
            "Veggies": veggies,
            "HvyAlcoholConsump": alcohol,
            "DiffWalk": diff_walk,
            "MentHlth": ment_days,
            "PhysHlth": phys_days,
        }
    )
    prob = float(model.predict_proba(row)[0])
    flagged = prob >= model.threshold
    average = metrics["prevalence"]

    st.divider()
    st.subheader("Your result")
    col1, col2, col3 = st.columns(3)
    col1.metric("Estimated probability", f"{prob:.0%}")
    col2.metric("Survey average", f"{average:.0%}")
    col3.metric("Your BMI", f"{bmi:.1f}")

    st.write(
        f"Among survey respondents who answered the way you did, about **{round(prob * 100)} in 100** "
        f"had been told by a doctor that they have diabetes. Across everyone surveyed it was "
        f"{round(average * 100)} in 100."
    )
    if flagged:
        st.info(
            f"This is above the screening threshold of {model.threshold:.0%}. That does **not** mean you "
            f"have diabetes: about {round(metrics['ppv'] * 10)} in 10 people flagged at this level do. "
            "It does mean a screening blood test is worth asking your doctor about.",
            icon="🔎",
        )
    else:
        st.success(
            f"This is below the screening threshold of {model.threshold:.0%}. That is reassuring but not "
            f"a guarantee: the threshold misses about {round((1 - metrics['sensitivity']) * 10)} in 10 "
            "people who do have diabetes, and more among adults under 45. Keep up routine health checks.",
            icon="✅",
        )
    if not BMI_MIN <= bmi <= BMI_MAX:
        st.caption(
            f"Your BMI is outside the {BMI_MIN:.0f}-{BMI_MAX:.0f} range the model learned from, so it was "
            "treated as the nearest end of that range."
        )

    st.subheader("What moved your estimate")
    typical_age = AGE_BANDS[int(model.reference["Age"])]
    typical_health = GENERAL_HEALTH[int(model.reference["GenHlth"])].lower()
    st.caption(
        f"Each answer is compared with a typical respondent (age {typical_age}, BMI "
        f"{model.reference['BMI']:.0f}, {typical_health} health, no diagnosed conditions). "
        "These are associations in survey data, not causes."
    )
    contributions = model.explain(row)
    contributions = contributions[contributions["contribution"].abs() >= 0.05]
    raised = contributions[contributions["contribution"] > 0]
    lowered = contributions[contributions["contribution"] < 0]
    col1, col2 = st.columns(2)
    for column, title, part in [(col1, "Raised it", raised), (col2, "Lowered it", lowered)]:
        with column:
            st.markdown(f"**{title}**")
            if part.empty:
                st.caption("Nothing notable.")
            biggest = contributions["contribution"].abs().max()
            for item in part.itertuples():
                st.progress(
                    min(1.0, abs(item.contribution) / biggest),
                    text=describe(item.feature, item.value),
                )

with st.expander("How this works and what it cannot tell you"):
    st.markdown(
        f"""
- **Model.** A logistic regression trained on {model.meta["rows"]["train"]:,} respondents to the
  CDC's 2015 Behavioral Risk Factor Surveillance System survey and tested on
  {model.meta["rows"]["test"]:,} others (ROC-AUC {metrics["roc_auc"]:.2f}).
- **Threshold.** People at or above {model.threshold:.0%} are flagged. On the test set that catches
  {metrics["sensitivity"]:.0%} of people with diabetes and correctly clears {metrics["specificity"]:.0%}
  of people without it.
- **It describes existing diabetes, not future risk.** The survey is a snapshot, so the estimate is
  the chance that someone like you *already has a diagnosis*, not the chance of developing diabetes later.
- **It is American.** Diet, healthcare and body composition differ in Singapore. For example, Singapore
  uses lower BMI cut-offs for Asian adults than the US does, so the model probably understates the
  effect of BMI here.
- **It is weaker for younger adults.** Under 45, the threshold catches fewer than half of cases.
- **Nothing you enter is stored.**
"""
    )
