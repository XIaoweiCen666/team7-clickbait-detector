import joblib
import streamlit as st
from anthropic import Anthropic


# --------------------------------------------------
# Page settings
# --------------------------------------------------
st.set_page_config(
    page_title="Clickbait Detector",
    page_icon="📰",
    layout="centered"
)


# --------------------------------------------------
# Load the saved TF-IDF and SVM model
# --------------------------------------------------
@st.cache_resource
def load_model():
    model_bundle = joblib.load("clickbait_model.joblib")

    tfidf = model_bundle["tfidf"]
    svm_model = model_bundle["model"]
    threshold = model_bundle.get("threshold", 0.5)

    return tfidf, svm_model, threshold


tfidf, svm_model, threshold = load_model()


# --------------------------------------------------
# Connect to Anthropic API
# --------------------------------------------------
@st.cache_resource
def load_anthropic_client():
    return Anthropic(
        api_key=st.secrets["ANTHROPIC_API_KEY"],
        timeout=30.0,
        max_retries=1
    )


client = load_anthropic_client()

CLAUDE_MODEL = st.secrets.get(
    "ANTHROPIC_MODEL",
    "claude-haiku-4-5-20251001"
)


# --------------------------------------------------
# Classify a headline with TF-IDF and SVM
# --------------------------------------------------
def classify_headline(headline):
    headline = headline.strip()

    headline_vector = tfidf.transform([headline])

    clickbait_probability = float(
        svm_model.predict_proba(headline_vector)[0, 1]
    )

    if clickbait_probability >= threshold:
        label = "Clickbait"
    else:
        label = "Non-Clickbait"

    return label, clickbait_probability


# --------------------------------------------------
# Rewrite a clickbait headline with Claude
# --------------------------------------------------
def rewrite_headline(headline):
    prompt = f"""
You are a professional news editor.

Rewrite the following clickbait headline as a neutral,
clear, factual, and informative news headline.

Rules:
- Preserve only facts contained in the original headline.
- Preserve the original tense and causal relationship.
- Do not invent names, numbers, causes, events, or outcomes.
- Remove exaggeration, emotional language, all-caps,
  and curiosity-gap phrases.
- Use direct and concise language.
- If there is not enough factual information for an accurate
  rewrite, return exactly: INSUFFICIENT_CONTEXT
- Return only the rewritten headline.

Original headline:
{headline}
"""

    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=100,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.content[0].text.strip()


# --------------------------------------------------
# Website interface
# --------------------------------------------------
st.title("📰 Clickbait Detector and AI Rewriter")

st.write(
    "Enter an English news headline. The trained TF-IDF and "
    "Linear SVM model will detect whether it is clickbait. "
    "If it is clickbait, Claude will rewrite it."
)

headline = st.text_area(
    "News Headline",
    placeholder="Enter an English news headline...",
    height=120
)

analyze_button = st.button(
    "Detect and Rewrite",
    type="primary",
    use_container_width=True
)


# --------------------------------------------------
# Process user input
# --------------------------------------------------
if analyze_button:

    headline = headline.strip()

    if not headline:
        st.warning("Please enter a headline.")

    else:
        try:
            # Detect original headline
            original_label, original_probability = (
                classify_headline(headline)
            )

            st.subheader("Original Headline Evaluation")

            if original_label == "Clickbait":
                st.error("🚨 Clickbait")
            else:
                st.success("✅ Non-Clickbait")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Clickbait Probability",
                    f"{original_probability:.2%}"
                )

            with col2:
                st.metric(
                    "Non-Clickbait Probability",
                    f"{1 - original_probability:.2%}"
                )

            # Do not rewrite non-clickbait headlines
            if original_label == "Non-Clickbait":
                st.info("No rewrite is needed.")

            else:
                with st.spinner(
                    "Rewriting the headline with Claude..."
                ):
                    rewritten_headline = rewrite_headline(
                        headline
                    )

                st.subheader("AI Rewrite")

                if (
                    rewritten_headline
                    == "INSUFFICIENT_CONTEXT"
                ):
                    st.warning(
                        "The original headline does not contain "
                        "enough factual information for an "
                        "accurate rewrite."
                    )

                else:
                    st.write(rewritten_headline)

                    # Detect rewritten headline again
                    rewritten_label, rewritten_probability = (
                        classify_headline(
                            rewritten_headline
                        )
                    )

                    if rewritten_label == "Clickbait":
                        st.warning(
                            "🚨 The rewritten headline is still "
                            "classified as Clickbait."
                        )
                    else:
                        st.success(
                            "✅ The rewritten headline is now "
                            "classified as Non-Clickbait."
                        )

                    probability_reduction = (
                        original_probability
                        - rewritten_probability
                    )

                    col3, col4 = st.columns(2)

                    with col3:
                        st.metric(
                            "New Clickbait Probability",
                            f"{rewritten_probability:.2%}"
                        )

                    with col4:
                        st.metric(
                            "Probability Reduction",
                            f"{probability_reduction:.2%}"
                        )

        except Exception as error:
            st.error(
                f"Processing failed: {error}"
            )