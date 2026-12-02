import base64
import hashlib
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from product_recommender import recommend_products


# =========================================================
# 1. PATHS AND PAGE CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="SmartSkin AI | Your Skincare Companion",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =========================================================
# 2. CSS AND IMAGE HELPERS
# =========================================================

def load_css():
    css_path = BASE_DIR / "style.css"

    if not css_path.exists():
        st.error("style.css was not found beside app.py.")
        st.stop()

    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True,
    )


def get_image_data(filename):
    """Return an image as a base64 data URI."""
    path = ASSETS_DIR / filename

    if not path.exists():
        return None

    image_data = base64.b64encode(path.read_bytes()).decode("utf-8")
    extension = path.suffix.lower()

    mime_type = "image/png" if extension == ".png" else "image/jpeg"

    return f"data:{mime_type};base64,{image_data}"


def image_banner(filename, alt_text, class_name="section-image-banner"):
    """Display a wide, short image banner."""
    image_uri = get_image_data(filename)

    if image_uri:
        st.html(f"""
        <div class="{class_name}">
            <img src="{image_uri}" alt="{alt_text}">
        </div>
        """)
    else:
        st.warning(f"Image not found: assets/{filename}")


def section_heading(tag, heading, description):
    st.html(f"""
    <div class="section-heading">
        <div class="section-tag">{tag}</div>
        <h2>{heading}</h2>
        <p>{description}</p>
    </div>
    """)


load_css()


# =========================================================
# 3. LOAD TRAINED MODELS
# =========================================================

@st.cache_resource
def load_models():
    feature_extractor = tf.keras.models.load_model(
        str(MODELS_DIR / "smartskin_mobilenetv2_extractor.keras")
    )

    svm_model = joblib.load(
        MODELS_DIR / "smartskin_optimized_svm.pkl"
    )

    return feature_extractor, svm_model


try:
    feature_extractor, svm_model = load_models()

except Exception as error:
    st.error(
        "The trained models could not be loaded. "
        "Check that both model files are inside the models folder."
    )
    st.caption(str(error))
    st.stop()


# =========================================================
# 4. ACNE SEVERITY PREDICTION
# =========================================================

def predict_acne(image):
    image = image.convert("RGB")

    image = ImageOps.pad(
        image,
        (224, 224),
        method=Image.Resampling.LANCZOS,
    )

    image_array = np.asarray(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

    features = feature_extractor.predict(
        image_array,
        verbose=0,
    )

    prediction = int(svm_model.predict(features)[0])

    severity_labels = {
        0: "Mild",
        1: "Moderate",
        2: "Severe",
        3: "Very Severe",
    }

    return severity_labels[prediction]


# =========================================================
# 5. HERO SECTION WITH FULL-WIDTH IMAGE AND NAVIGATION
# =========================================================

hero_image = get_image_data("new_hero.jpg")

if not hero_image:
    st.error(
        "Hero image not found. Place new_hero.jpg inside your assets folder."
    )
    st.stop()


st.html(f"""
<section class="hero-section" id="home">

    <img
        class="hero-background"
        src="{hero_image}"
        alt="Skincare editorial background"
    >

    <div class="hero-overlay"></div>

    <nav class="hero-navbar">

        <a href="#home" class="brand">
            <span class="brand-icon">✦</span>
            <span>SmartSkin AI</span>
        </a>

        <div class="nav-links">
            <a href="#home">Home</a>
            <a href="#about">About</a>
            <a href="#how-it-works">How It Works</a>
            <a href="#analysis">Skin Analysis</a>
            <a href="#routine">Your Routine</a>
            <a href="#products">Products</a>
        </div>

    </nav>

    <div class="hero-content">

        <div class="hero-eyebrow">
            YOUR PERSONAL SKINCARE COMPANION
        </div>

        <h1>
            Elevate Your Skin.<br>
            <em>Refine Your Confidence.</em>
        </h1>

        <p>
            Explore experimental AI-powered acne severity classification
            and personalized skincare suggestions. Discover routines and
            product recommendations shaped around your skin profile.
        </p>

        <div class="hero-actions">
            <a href="#analysis" class="primary-button">
                Start Your Skin Journey →
            </a>

            <a href="#how-it-works" class="secondary-button">
                Discover how it works
            </a>
        </div>

        <div class="hero-note">
            SMARTER INSIGHTS · PERSONALIZED CARE · HEALTHIER HABITS
        </div>

    </div>

</section>
""")


# =========================================================
# 6. ABOUT SMARTSKIN AI
# =========================================================

st.html('<div id="about" class="section-anchor"></div>')

section_heading(
    "GET TO KNOW US",
    "A More Thoughtful Way to Explore Skincare",
    "SmartSkin AI brings experimental image classification together "
    "with practical, questionnaire-led skincare guidance.",
)

image_banner(
    "smartskin_banner.png",
    "SmartSkin AI facial analysis",
)

st.html("""
<div class="editorial-panel about-panel">

    <div class="panel-kicker">THE SMARTSKIN APPROACH</div>

    <h3>Technology with a personal touch.</h3>

    <p>
        Skincare is not one-size-fits-all. SmartSkin AI combines an
        experimental four-class acne image classifier with information
        you provide about your skin type, concerns and preferences.
    </p>

    <div class="feature-grid">

        <div class="feature-item">
            <span class="feature-number">01</span>
            <div>
                <b>AI-assisted image analysis</b>
                <small>
                    Experimental acne-severity classification from a facial image.
                </small>
            </div>
        </div>

        <div class="feature-item">
            <span class="feature-number">02</span>
            <div>
                <b>Personalized skincare profile</b>
                <small>
                    Questionnaire responses guide your routine suggestions.
                </small>
            </div>
        </div>

        <div class="feature-item">
            <span class="feature-number">03</span>
            <div>
                <b>Branded product discovery</b>
                <small>
                    Catalogue-based matches with original listed prices and currencies.
                </small>
            </div>
        </div>

    </div>

</div>
""")

st.html("""
<div class="mini-stats">

    <div>
        <strong>4</strong>
        <span>Acne severity classes</span>
    </div>

    <div>
        <strong>AI + SVM</strong>
        <span>Experimental image model</span>
    </div>

    <div>
        <strong>AM / PM</strong>
        <span>Routine guidance</span>
    </div>

    <div>
        <strong>Multi-brand</strong>
        <span>Product catalogue</span>
    </div>

</div>
""")


# =========================================================
# 7. HOW IT WORKS
# =========================================================

st.html('<div id="how-it-works" class="section-anchor"></div>')

section_heading(
    "YOUR SKINCARE JOURNEY",
    "Simple Steps. Clearer Guidance.",
    "Move from an image and a few profile details to a practical "
    "skincare starting point.",
)

step_columns = st.columns(3, gap="large")

step_content = [
    (
        "01",
        "Capture",
        "Upload a facial image or take a photo when you are ready.",
        "✧",
    ),
    (
        "02",
        "Analyze",
        "The experimental model predicts one of four acne-severity classes.",
        "◉",
    ),
    (
        "03",
        "Personalize",
        "Complete the questionnaire to explore routine guidance and product matches.",
        "♡",
    ),
]

for column, (number, title, description, symbol) in zip(
    step_columns,
    step_content,
):
    with column:
        st.html(f"""
        <div class="journey-card">

            <div class="journey-top">
                <span class="journey-icon">{symbol}</span>
                <span class="journey-number">{number}</span>
            </div>

            <h3>{title}</h3>
            <p>{description}</p>

        </div>
        """)


st.html("""
<div class="journey-banner">

    <div>
        <span class="panel-kicker">A NOTE ON THE TECHNOLOGY</span>

        <h3>Helpful exploration, not a medical diagnosis.</h3>

        <p>
            The image model is an academic prototype. It may make mistakes
            and should not be used to diagnose or assess a medical condition.
        </p>
    </div>

    <span class="banner-mark">✦</span>

</div>
""")


# =========================================================
# 8. AI SKIN ANALYSIS
# =========================================================

st.html('<div id="analysis" class="section-anchor"></div>')

section_heading(
    "DISCOVER YOUR SKIN",
    "AI Skin Analysis",
    "Upload a clear, well-lit facial image or use your camera "
    "to try the experimental classifier.",
)

image_banner(
    "skincare_texture.jpg",
    "Skincare texture and ingredients",
)

st.html("""
<div class="image-caption-panel">
    <h3>For a more useful result</h3>
    <p>
        Use a clear, front-facing image with even lighting.
        Avoid heavy filters, strong shadows or images that obscure the skin.
    </p>
</div>
""")

with st.container(border=True):

    st.subheader("Your facial image")

    upload_col, camera_col = st.columns(2, gap="large")

    with upload_col:
        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            key="skin_upload",
        )

    camera_image = None

    with camera_col:

        if st.button("Turn On Camera", key="open_camera"):
            st.session_state["camera_enabled"] = True
            st.rerun()

        if st.session_state.get("camera_enabled", False):

            camera_image = st.camera_input(
                "Take a photo",
                key="skin_camera",
            )

            if st.button("Turn Off Camera", key="close_camera"):
                st.session_state["camera_enabled"] = False
                st.session_state.pop("skin_camera", None)
                st.rerun()

        else:
            st.caption("Camera is off. Turn it on when you are ready.")

    selected_image = (
        camera_image
        if camera_image is not None
        else uploaded_image
    )

    if selected_image is not None:

        image = Image.open(selected_image).convert("RGB")

        st.image(
            image,
            caption="Selected facial image",
            width=320,
        )

        image_id = hashlib.md5(
            selected_image.getvalue()
        ).hexdigest()

        if st.session_state.get("image_id") != image_id:
            st.session_state["image_id"] = image_id
            st.session_state.pop("prediction_result", None)

        if st.button(
            "Analyze Acne Severity",
            key="analyze_button",
            type="primary",
        ):

            with st.spinner("Analyzing your image..."):
                result = predict_acne(image)

            st.session_state["prediction_result"] = result
            st.rerun()

        if "prediction_result" in st.session_state:

            st.html(f"""
            <div class="result-panel">

                <span class="panel-kicker">MODEL OUTPUT</span>

                <h3>Predicted category</h3>

                <strong>
                    {st.session_state["prediction_result"]}
                </strong>

                <p>
                    This is an experimental four-class prediction,
                    not a medical diagnosis. The model can be incorrect.
                </p>

            </div>
            """)

    else:
        st.info("Upload an image or turn on your camera to begin.")


st.html("""
<div class="disclaimer">
    <strong>Important:</strong> SmartSkin AI is an academic research prototype.
    It does not diagnose skin conditions or replace professional dermatological
    advice. The classifier always selects one of its four trained classes.
</div>
""")


# =========================================================
# 9. SKINCARE QUESTIONNAIRE
# =========================================================

st.html('<div id="routine" class="section-anchor"></div>')

section_heading(
    "MADE AROUND YOUR NEEDS",
    "Build Your Skincare Profile",
    "A few details help us tailor general skincare suggestions "
    "and catalogue matches to your preferences.",
)

with st.container(border=True):

    st.html("""
    <div class="form-intro">

        <span class="panel-kicker">YOUR SKIN, YOUR PREFERENCES</span>

        <h3>Let's understand your skin.</h3>

        <p>
            Answer the questions below. You can update your answers
            by submitting the form again.
        </p>

    </div>
    """)

    with st.form("skincare_questionnaire"):

        skin_type = st.selectbox(
            "1. What is your skin type?",
            [
                "Select",
                "Oily",
                "Dry",
                "Combination",
                "Normal",
                "Not sure",
            ],
        )

        sensitivity = st.radio(
            "2. How sensitive is your skin?",
            [
                "Not sensitive",
                "Slightly sensitive",
                "Very sensitive",
                "Not sure",
            ],
            horizontal=True,
        )

        main_concern = st.selectbox(
            "3. What is your main skin concern?",
            [
                "Select",
                "Acne and pimples",
                "Blackheads and whiteheads",
                "Dark spots and acne marks",
                "Excess oil",
                "Dryness",
                "Uneven skin texture",
            ],
        )

        current_routine = st.radio(
            "4. Do you currently follow a skincare routine?",
            [
                "Yes, regularly",
                "Sometimes",
                "No",
            ],
            horizontal=True,
        )

        product_preference = st.selectbox(
            "5. What type of skincare products do you prefer?",
            [
                "No preference",
                "Affordable products",
                "Natural or fragrance-free products",
                "Dermatologist-recommended products",
            ],
        )

        allergies = st.text_input(
            "6. Do you have any known skincare ingredient allergies? (Optional)",
            placeholder="Enter ingredients or type None",
        )

        submitted = st.form_submit_button(
            "Create My Skincare Profile",
            type="primary",
        )


if submitted:

    if skin_type == "Select" or main_concern == "Select":

        st.warning(
            "Please select your skin type and main concern."
        )

    else:

        st.session_state["skincare_answers"] = {
            "Skin Type": skin_type,
            "Sensitivity": sensitivity,
            "Main Concern": main_concern,
            "Current Routine": current_routine,
            "Product Preference": product_preference,
            "Allergies": allergies,
        }

        st.success("Your skincare profile has been created.")


# =========================================================
# 10. PERSONALIZED SKINCARE ROUTINE
# =========================================================

if "skincare_answers" in st.session_state:

    answers = st.session_state["skincare_answers"]

    skin_type = answers["Skin Type"]
    sensitivity = answers["Sensitivity"]
    concern = answers["Main Concern"]
    allergy_text = answers["Allergies"].strip()

    section_heading(
        "YOUR PERSONALIZED GUIDE",
        "A Routine to Start With",
        "A simple AM and PM structure based on your questionnaire responses.",
    )

    moisturizer = {
        "Oily": "a lightweight, oil-free moisturizer",
        "Dry": "a richer, hydrating cream moisturizer",
        "Combination": "a balanced, non-comedogenic moisturizer",
        "Normal": "a gentle daily moisturizer",
        "Not sure": "a gentle, non-comedogenic moisturizer",
    }.get(
        skin_type,
        "a gentle moisturizer",
    )

    morning_col, evening_col = st.columns(2, gap="large")

    with morning_col:

        st.html("""
        <div class="routine-heading morning">
            <span>☀</span>
            <div>
                <small>EVERY MORNING</small>
                <h3>AM Routine</h3>
            </div>
        </div>
        """)

        with st.container(border=True):

            st.markdown("**01 · Cleanse**")
            st.write("Use a gentle cleanser suited to your skin.")

            st.markdown("**02 · Moisturize**")
            st.write(f"Apply {moisturizer}.")

            st.markdown("**03 · Protect**")
            st.write(
                "Finish with broad-spectrum SPF 30 or higher sunscreen."
            )

    with evening_col:

        st.html("""
        <div class="routine-heading evening">
            <span>☾</span>
            <div>
                <small>EVERY EVENING</small>
                <h3>PM Routine</h3>
            </div>
        </div>
        """)

        with st.container(border=True):

            st.markdown("**01 · Cleanse**")
            st.write(
                "Gently remove sunscreen, makeup, dirt and excess oil."
            )

            st.markdown("**02 · Moisturize**")
            st.write(
                "Apply moisturizer to support the skin barrier."
            )

    st.html("""
    <div class="subsection-title">
        <span>PERSONAL NOTES</span>
        <h3>Suggestions for your profile</h3>
    </div>
    """)

    suggestions = []

    if sensitivity == "Very sensitive":

        suggestions.extend([
            "Prefer fragrance-free products where possible.",
            "Introduce one new product at a time and patch-test first.",
        ])

    elif sensitivity == "Slightly sensitive":

        suggestions.extend([
            "Choose gentle formulas and introduce products gradually.",
            "Avoid starting several active ingredients at the same time.",
        ])

    else:

        suggestions.append(
            "Introduce new products gradually and monitor how your skin responds."
        )

    concern_suggestions = {
        "Acne and pimples": [
            "Consider non-comedogenic products.",
            "Avoid picking or squeezing blemishes.",
        ],
        "Blackheads and whiteheads": [
            "Choose non-comedogenic products.",
            "Avoid harsh scrubs.",
        ],
        "Dark spots and acne marks": [
            "Use broad-spectrum sunscreen daily.",
            "Avoid picking at blemishes.",
        ],
        "Excess oil": [
            "Choose lightweight moisturizers.",
            "Avoid over-washing your face.",
        ],
        "Dryness": [
            "Choose gentle, hydrating products.",
            "Avoid harsh cleansers and very hot water.",
        ],
        "Uneven skin texture": [
            "Keep the routine gentle and consistent.",
            "Avoid aggressive exfoliation.",
        ],
    }

    suggestions.extend(
        concern_suggestions.get(concern, [])
    )

    suggestion_cols = st.columns(2)

    for index, suggestion in enumerate(suggestions):

        with suggestion_cols[index % 2]:

            st.html(f"""
            <div class="suggestion-chip">
                <span>✦</span>
                {suggestion}
            </div>
            """)

    if allergy_text and allergy_text.lower() not in [
        "none",
        "no",
        "none known",
    ]:

        st.warning(
            f"You reported: {allergy_text}. Review full ingredient lists carefully. "
            "The catalogue filter is not a guarantee that a product is allergy-safe."
        )

    st.caption(
        "These are general skincare suggestions, not medical treatment. "
        "Persistent, painful or severe acne should be assessed by a dermatologist."
    )

else:

    st.info(
        "Complete and submit the skincare profile to generate your routine."
    )


# =========================================================
# 11. PERSONALIZED PRODUCT RECOMMENDATIONS
# =========================================================

if "skincare_answers" in st.session_state:

    answers = st.session_state["skincare_answers"]

    concern_mapping = {
        "Acne and pimples": "acne",
        "Blackheads and whiteheads": "blackheads",
        "Dark spots and acne marks": "dark spots",
        "Excess oil": "oil",
        "Dryness": "dryness",
        "Uneven skin texture": "texture",
    }

    product_profile = {
        "skin_type": answers["Skin Type"].lower(),
        "main_concern": concern_mapping.get(
            answers["Main Concern"],
            answers["Main Concern"].lower(),
        ),
        "allergies": answers["Allergies"],
        "preferred_market": "both",
    }

    st.html('<div id="products" class="section-anchor"></div>')

    section_heading(
        "PERSONALIZED PRODUCT MATCHES",
        "Products to Explore",
        "Catalogue-based suggestions matched to your skin profile. "
        "Check the seller's page for current ingredients, price and stock.",
    )

    image_banner(
        "skincare_products.jpg",
        "Skincare product selection",
    )

    st.html("""
    <div class="editorial-panel product-intro">

        <div class="panel-kicker">A CURATED STARTING POINT</div>

        <h3>Find products that fit your routine.</h3>

        <p>
            Recommendations are ranked using catalogue attributes such as
            skin type, concern, ingredient information and listed availability.
            The match score is a heuristic catalogue score, not a probability
            or clinical assessment.
        </p>

        <p class="small-note">
            Prices are shown in their original catalogue currency.
            Product details and availability may change; verify them
            with the seller before purchasing.
        </p>

    </div>
    """)

    try:

        recommended_products = recommend_products(
            profile=product_profile,
            top_n=8,
        )

        if recommended_products:

            for start in range(0, len(recommended_products), 2):

                product_cols = st.columns(2, gap="large")

                for column, product in zip(
                    product_cols,
                    recommended_products[start:start + 2],
                ):

                    with column:

                        with st.container(border=True):

                            st.markdown(
                                f"### {product['product_name']}"
                            )

                            st.markdown(
                                f"**{product['brand']}** · "
                                f"{product['category']}"
                            )

                            if (
                                product.get("original_price")
                                and product.get("original_currency")
                            ):

                                st.markdown(
                                    f'<div class="product-price">'
                                    f'{product["original_price"]} '
                                    f'{product["original_currency"]}'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )

                            else:

                                st.markdown(
                                    '<div class="product-price">'
                                    'Price not listed</div>',
                                    unsafe_allow_html=True,
                                )

                            st.progress(
                                max(
                                    0,
                                    min(
                                        100,
                                        int(float(product.get("match_score", 0))),
                                    ),
                                ),
                                text=(
                                    "Catalogue match score: "
                                    f"{product.get('match_score', 0)}%"
                                ),
                            )

                            if product.get("key_ingredients"):

                                st.write(
                                    "**Key ingredients:** "
                                    + product["key_ingredients"]
                                )

                            reasons = product.get("reasons", [])

                            if reasons:

                                st.write(
                                    "**Why it appears here:** "
                                    + "; ".join(reasons)
                                )

                            if product.get("ingredient_information_missing"):

                                st.warning(
                                    "Ingredient information is incomplete. "
                                    "Check the manufacturer's full ingredient list."
                                )

                            if product.get("availability_status"):

                                st.caption(
                                    "Catalogue availability: "
                                    + str(product["availability_status"])
                                    + ". Confirm current stock with the seller."
                                )

                            if product.get("purchase_url"):

                                st.link_button(
                                    "View Product",
                                    product["purchase_url"],
                                    use_container_width=True,
                                )

        else:

            st.info(
                "No matching products were found in the current catalogue."
            )

    except Exception as error:

        st.error(
            "Product recommendations could not be loaded. "
            "Check product_recommender.py and the product catalogue."
        )

        st.caption(str(error))


# =========================================================
# 12. FOOTER
# =========================================================

st.html("""
<div class="footer">

    <div class="footer-brand">
        <span>✦</span> SmartSkin AI
    </div>

    <p>Understand your skin. Care for it smarter.</p>

    <div class="footer-rule"></div>

    <p class="footer-small">
        Academic Research Project · AI-Powered Skincare Exploration
    </p>

    <p class="footer-small">
        SmartSkin AI does not provide medical diagnoses.
    </p>

</div>
""")