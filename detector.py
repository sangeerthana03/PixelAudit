import streamlit as st
import numpy as np
import hashlib

from PIL import Image
from pathlib import Path
from threading import Lock


# ================= PAGE CONFIGURATION =================

st.set_page_config(
    page_title="PixelAudit",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ================= CUSTOM CSS =================

st.html("""
<style>

.stApp {
    background: radial-gradient(
        ellipse at top,
        #19283F 0%,
        #0D1525 45%,
        #080E19 100%
    );
    color: #F1F5F9;
}

[data-testid="stHeader"] {
    background-color: transparent;
}

[data-testid="stSidebar"] {
    background-color: #111C2D;
    border-right: 1px solid #26364D;
}

.block-container {
    max-width: 1200px;
    padding-top: 1.5rem !important;
    padding-bottom: 1rem !important;
}

[data-testid="stMain"] hr {
    margin-top: 10px !important;
    margin-bottom: 10px !important;
}


/* ================= BRANDING ================= */

.brand-name {
    font-size: 40px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -1.5px;
    margin-bottom: 4px;
    line-height: 1.2;
}

.brand-accent {
    color: #38BDF8;
}

.brand-tagline {
    font-size: 11px;
    font-weight: 400;
    color: #91A9C2;
    white-space: nowrap;
    line-height: 1.4;
    margin-bottom: 15px;
}


/* ================= SIDEBAR LAYOUT ================= */

.sidebar-layout {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: calc(100dvh - 150px);
    gap: 20px;
}

.sidebar-section-title {
    font-size: 17px;
    font-weight: 650;
    color: #E2E8F0;
    margin-top: 20px;
    margin-bottom: 20px;
}

.sidebar-label {
    color: #94A3B8;
    font-size: 13px;
    margin-bottom: 7px;
}

.sidebar-value {
    color: #F1F5F9;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 24px;
}

.sidebar-divider {
    border: none;
    height: 1px;
    background-color: #2D3C50;
    margin: 18px 0;
}

.sidebar-instructions {
    color: #CBD5E1;
    font-size: 14px;
    line-height: 1.8;
    padding-left: 18px;
    margin: 0;
}

.sidebar-instructions li {
    margin-bottom: 12px;
}


/* ================= MAIN HEADER ================= */

.badge-container {
    text-align: center;
    margin-bottom: 12px;
}

.top-badge {
    display: inline-block;
    color: #67D9ED;
    background-color: #102B3B;
    border: 1px solid #225567;
    padding: 7px 18px;
    border-radius: 30px;
    font-size: 12px;
}

.hero-title {
    text-align: center;
    color: #F8FAFC;
    font-size: clamp(30px, 4vw, 48px);
    font-weight: 750;
    letter-spacing: -1.5px;
    line-height: 1.2;
    margin-top: 0px;
    margin-bottom: 7px;
}

.gradient-text {
    background: linear-gradient(
        90deg, #06B6D4, #60A5FA
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    text-align: center;
    font-size: 16px;
    color: #94A3B8;
    line-height: 1.5;
    max-width: 680px;
    margin: auto;
}


/* ================= FILE UPLOADER ================= */

[data-testid="stFileUploaderDropzone"] {
    background-color: #111C2D;
    border: 1px dashed #334155;
    border-radius: 12px;
    padding: 20px;
}

[data-testid="stFileUploaderDropzone"] button {
    background-color: #1E293B;
    color: white;
    border: 1px solid #334155;
    border-radius: 8px;
}

[data-testid="stFileUploaderDropzone"] small {
    color: #94A3B8;
}


/* ================= ANALYZE BUTTON ================= */

.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg, #06B6D4, #2563EB
    );
    color: white;
    font-weight: 600;
    font-size: 16px;
    padding: 12px;
    border: none;
    border-radius: 10px;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg, #0891B2, #1D4ED8
    );
    color: white;
}


/* ================= IMAGE PREVIEW ================= */

[data-testid="stImage"] img {
    border-radius: 12px;
}


/* ================= BOTTOM FOOTER ================= */

[data-testid="stMainBlockContainer"]
> [data-testid="stVerticalBlock"] {
    min-height: calc(100dvh - 3rem);
}

[data-testid="stMainBlockContainer"]
> [data-testid="stVerticalBlock"]
> :has(.footer-text) {
    margin-top: auto;
}

.footer-text {
    text-align: center;
    color: #64748B;
    font-size: 12px;
    border-top: 1px solid #26364D;
    padding-top: 18px;
    padding-bottom: 10px;
}

</style>
""")


# ================= MODEL PATH =================

model_path = Path(__file__).parent / "vgg19_optimized.tflite"


# ================= LOAD MODEL =================

@st.cache_resource(show_spinner=False)
def load_model():

    import tensorflow as tf

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path),
        num_threads=4
    )

    interpreter.allocate_tensors()

    return interpreter, Lock()


# ================= PREDICTION FUNCTION =================

def predict_image(image):

    interpreter, lock = load_model()

    img = image.convert('RGB')

    img = img.resize(
        (224, 224),
        Image.Resampling.NEAREST
    )

    img1 = np.asarray(img, dtype=np.float32)

    # RGB to BGR
    img1 = img1[:, :, ::-1].copy()

    # VGG19 preprocessing
    img1[:, :, 0] -= 103.939
    img1[:, :, 1] -= 116.779
    img1[:, :, 2] -= 123.68

    img1 = img1.reshape(1, 224, 224, 3)

    with lock:

        input_details = interpreter.get_input_details()

        output_details = interpreter.get_output_details()

        interpreter.set_tensor(
            input_details[0]['index'],
            img1
        )

        interpreter.invoke()

        pred = interpreter.get_tensor(
            output_details[0]['index']
        )

    index = np.argmax(pred)

    datadir = ['FAKE', 'REAL']

    prediction = datadir[index]

    fake_score = float(pred[0][0]) * 100

    real_score = float(pred[0][1]) * 100

    return prediction, fake_score, real_score


# ================= SESSION STATE =================

if "result" not in st.session_state:

    st.session_state.result = None


if "image_id" not in st.session_state:

    st.session_state.image_id = None


# ================= SIDEBAR =================

with st.sidebar:

    st.html(

        '<div class="sidebar-layout">'


        # ---------- Branding ----------

        '<div>'

        '<div class="brand-name">'
        'Pixel<span class="brand-accent">Audit</span>'
        '</div>'

        '<div class="brand-tagline">'
        'Uncovering the truth behind every pixel'
        '</div>'

        '</div>'


        # ---------- Model Information ----------

        '<div>'

        '<hr class="sidebar-divider">'

        '<div class="sidebar-section-title">'
        'Model Information'
        '</div>'

        '<div class="sidebar-label">'
        'Architecture'
        '</div>'

        '<div class="sidebar-value">'
        'VGG19'
        '</div>'

        '<div class="sidebar-label">'
        'Technique'
        '</div>'

        '<div class="sidebar-value">'
        'Transfer Learning'
        '</div>'

        '<div class="sidebar-label">'
        'Classification'
        '</div>'

        '<div class="sidebar-value">'
        'Real / AI-Generated'
        '</div>'

        '</div>'


        # ---------- Instructions ----------

        '<div>'

        '<hr class="sidebar-divider">'

        '<div class="sidebar-section-title">'
        'Instructions'
        '</div>'

        '<ol class="sidebar-instructions">'
        '<li>Upload an image.</li>'
        '<li>Click Analyze Image.</li>'
        '<li>Expand the prediction to view scores.</li>'
        '</ol>'

        '</div>'

        '</div>'
    )


# ================= MAIN HEADER =================

st.html(

    '<div class="badge-container">'

    '<span class="top-badge">'
    'Advanced Image Authenticity Detection'
    '</span>'

    '</div>'

    '<div class="hero-title">'
    'Detect '
    '<span class="gradient-text">Fake &amp; AI Images</span>'
    ' Instantly'
    '</div>'

    '<div class="hero-description">'
    'Upload an image and analyze its authenticity '
    'using a trained deep learning model.'
    '</div>'
)

st.divider()


# ================= CENTERED MAIN LAYOUT =================

left, center, right = st.columns([1, 2, 1])


with center:


    # ================= IMAGE UPLOAD =================

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['jpg', 'jpeg', 'png', 'webp'],
        label_visibility="collapsed"
    )


    # ================= EMPTY STATE =================

    if uploaded_file is None:

        st.session_state.result = None

        st.session_state.image_id = None


    else:

        try:

            image = Image.open(
                uploaded_file
            ).convert('RGB')

            image_id = hashlib.sha256(
                uploaded_file.getvalue()
            ).hexdigest()

        except Exception as e:

            st.error(f"Invalid image: {e}")

            st.stop()


        # Reset result when another image is uploaded

        if st.session_state.image_id != image_id:

            st.session_state.result = None

            st.session_state.image_id = image_id


        # ================= IMAGE PREVIEW =================

        preview = image.copy()

        preview.thumbnail((600, 400))

        st.image(
            preview,
            width="stretch"
        )


        # ================= ANALYZE BUTTON =================

        analyze = st.button(
            "Analyze Image",
            type="primary",
            width="stretch"
        )


        if analyze:

            st.session_state.result = None

            if not model_path.exists():

                st.error(
                    "Optimized model file not found."
                )

            else:

                try:

                    with st.spinner("Analyzing image..."):

                        st.session_state.result = (
                            predict_image(image)
                        )

                except Exception as e:

                    st.error(f"Analysis failed: {e}")


        # ================= DISPLAY PREDICTION =================

        if st.session_state.result is not None:

            prediction, fake, real = (
                st.session_state.result
            )


            if prediction == "REAL":

                label = "Authentic Image"

                background = "#102820"

                border = "#285C46"

                color = "#4ADE80"


            else:

                label = "AI-Generated Image"

                background = "#2D1921"

                border = "#703942"

                color = "#FB7185"


            # ================= RESULT CARD STYLE =================

            st.html(f"""
<style>

[data-testid="stExpander"] details {{
    background-color: {background};
    border: 1px solid {border};
    border-radius: 12px;
}}

[data-testid="stExpander"] summary {{
    position: relative;
    padding: 18px 35px;
}}

[data-testid="stExpander"] summary
[data-testid="stMarkdownContainer"] {{
    width: 100%;
    text-align: center;
}}

[data-testid="stExpander"] summary p {{
    width: 100%;
    color: {color} !important;
    font-size: 24px;
    font-weight: 700;
    text-align: center !important;
    margin: 0;
}}

[data-testid="stExpander"] summary svg {{
    position: absolute;
    right: 15px;
    top: 50%;
    transform: translateY(-50%);
    color: {color};
}}

[data-testid="stExpanderDetails"] {{
    padding: 10px 20px 20px 20px;
}}

</style>
""")


            # ================= EXPANDABLE RESULT =================

            with st.expander(
                label,
                expanded=False
            ):


                # Show fake score first for AI-generated images

                if prediction == "FAKE":

                    st.write(
                        f":red[AI-Generated] — {fake:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, fake / 100))
                    )

                    st.write(
                        f":green[Real Image] — {real:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, real / 100))
                    )


                # Show real score first for authentic images

                else:

                    st.write(
                        f":green[Real Image] — {real:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, real / 100))
                    )

                    st.write(
                        f":red[AI-Generated] — {fake:.2f}%"
                    )

                    st.progress(
                        max(0.0, min(1.0, fake / 100))
                    )


                st.caption(
                    "Model scores are estimates, "
                    "not definitive proof of authenticity."
                )


# ================= FOOTER =================

st.html(
    '<div class="footer-text">'
    'Powered by VGG19'
    '</div>'
)