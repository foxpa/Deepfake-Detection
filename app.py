import base64
import html
import io

import streamlit as st
from PIL import Image
from prediction import predict_image

# =====================================================
# DISPLAY SETTINGS (do not affect the model's decision)
# =====================================================

LOW_QUALITY_BELOW = 50        # estimated JPEG quality that triggers a warning
HIGH_QUALITY_FROM = 85        # estimated JPEG quality labelled "high"
MIN_SIDE_PIXELS = 128         # shorter side below this is "very small"
MAX_ASPECT_RATIO = 1.3        # longer side / shorter side above this is "far from square"

# Optional interface extras: set any of these to False to switch it off
ANIMATE_MARKER = True         # 1. gauge marker slides to the result
SHOW_RESULT_ICON = True       # 2. icon beside the verdict
FADE_IN = True                # 3. result row fades in
SHOW_STEP_GUIDE = True        # 4. three-step guide on the empty screen
HOVER_HELP = True             # 5. explanation when hovering over a callout

# Standard JPEG luminance quantisation table (quality 50)
BASE_LUMA_TABLE = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99
]


def estimate_jpeg_quality(pil_image):
    """Approximate the quality of the last JPEG save. Returns None if unavailable."""
    tables = getattr(pil_image, "quantization", None)
    if not tables or 0 not in tables:
        return None

    file_total = sum(tables[0])

    def standard_total(quality):
        scale = 5000 // quality if quality < 50 else 200 - 2 * quality
        return sum(min(max((v * scale + 50) // 100, 1), 255) for v in BASE_LUMA_TABLE)

    return min(range(1, 101), key=lambda q: abs(standard_total(q) - file_total))


def check_input_shape(width, height):
    """Return (message, is_warning) describing the suitability of the image size."""
    problems = []
    if min(width, height) < MIN_SIDE_PIXELS:
        problems.append("very small image")
    if max(width, height) / min(width, height) > MAX_ASPECT_RATIO:
        problems.append("far from square, resizing will distort it")

    if problems:
        return "; ".join(problems), True
    if width == height:
        return "square image, no stretching", False
    return "near square, slight stretching", False


def image_to_data_uri(image):
    preview = image.copy()
    preview.thumbnail((480, 480))
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp { background-color: #F7F8FA; color: #263238; }
.block-container { max-width: 1200px; padding-top: 3.5rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #172B4D !important; }
p, label, span { color: #263238; }

.page-heading { font-size: 29px; font-weight: 650; color: #172B4D; margin-top: 8px; margin-bottom: 5px; }
.page-description { font-size: 14px; color: #64748B; margin-bottom: 24px; }
.section-label { font-size: 11px; font-weight: 700; letter-spacing: 1.2px; color: #64817F; margin-bottom: 12px; }

/* Result row: callouts on the left, verdict card on the right */
.result-row { display: flex; flex-wrap: wrap; gap: 32px; align-items: center; margin-bottom: 8px; }
.callout-area { flex: 1 1 460px; }
.callout-grid { display: grid; grid-template-columns: 1fr minmax(160px, 240px) 1fr; align-items: stretch; }
.photo-frame { background: #FFFFFF; border: 1px solid #CBD5E1; aspect-ratio: 1 / 1; display: flex; align-items: center; justify-content: center; }
.photo-frame img { width: 100%; height: 100%; object-fit: contain; }
.callout-side { display: flex; flex-direction: column; justify-content: space-around; }
.callout { font-size: 12px; color: #64748B; line-height: 1.5; }
.callout b { display: block; color: #172B4D; font-size: 13px; }
.callout.left { text-align: left; padding-right: 4px; }
.callout.right { text-align: right; padding-left: 4px; }
.arrow { position: relative; height: 1px; background: #64748B; margin: 3px 0; }
.arrow::after { content: ""; position: absolute; top: -3px; width: 6px; height: 6px; border-top: 1px solid #64748B; border-right: 1px solid #64748B; }
.left .arrow::after { left: 0; transform: rotate(-135deg); }
.right .arrow::after { right: 0; transform: rotate(45deg); }
.callout-note { font-size: 12px; color: #94A3B8; margin-top: 18px; line-height: 1.6; }

.verdict-card { flex: 1 1 380px; background: #FFFFFF; border: 2px solid; border-radius: 14px; padding: 24px 28px; }
.result-heading { font-size: 13px; font-weight: 800; color: #172B4D; }
.verdict-card b { font-weight: 700; color: #172B4D; }
.verdict-title { font-size: 31px; font-weight: 700; margin: 2px 0 6px 0; }
.verdict-text { font-size: 15px; color: #475569; line-height: 1.6; margin-top: 14px; }
.prob-boxes { display: flex; gap: 12px; margin-top: 12px; }
.prob-box { flex: 1; border: 2px solid #E1E6EC; border-radius: 10px; padding: 10px 14px; font-size: 13px; }
.gauge-title { font-size: 12px; color: #64748B; margin-top: 16px; }
.prob-big { font-size: 28px; font-weight: 700; color: #172B4D; }
.gauge { position: relative; padding-bottom: 20px; margin-top: 8px; }
.gauge-bar { display: flex; height: 14px; border-radius: 7px; overflow: hidden; }
.gauge-marker { position: absolute; top: 14px; width: 3px; height: 18px; background: #111827; transform: translateX(-50%); }
.gauge-labels { font-size: 12px; color: #475569; line-height: 1.7; }
.checks { border-top: 1px solid #E1E6EC; margin-top: 14px; padding-top: 14px; font-size: 14px; color: #475569; line-height: 1.8; }
.warn { color: #A66A12; font-weight: 600; }

/* Stacked information sections */
.info-card { background: #FFFFFF; border: 1px solid #E1E6EC; border-radius: 12px; padding: 18px 22px; margin-top: 14px; font-size: 14px; color: #334155; line-height: 1.7; }
.info-title { font-size: 17px; font-weight: 650; color: #172B4D; margin-bottom: 6px; }
.info-note { font-size: 12px; color: #64748B; margin-top: 10px; }

.footer { text-align: center; color: #94A3B8; font-size: 11px; letter-spacing: 0.5px; padding-top: 20px; }
[data-testid="stFileUploader"] { background-color: #FFFFFF; border: 1px dashed #B8C5D1; border-radius: 8px; padding: 12px; }
hr { border-color: #E1E6EC; }
</style>
""", unsafe_allow_html=True)


extra_css = []
if ANIMATE_MARKER:
    extra_css.append(
        "@keyframes slide-marker { from { left: 0%; } }"
        ".gauge-marker { animation: slide-marker 1.2s ease-out 0.3s backwards; }"
    )
if FADE_IN:
    extra_css.append(
        "@keyframes fade-up { from { opacity: 0; transform: translateY(10px); } }"
        ".result-row { animation: fade-up 0.6s ease-out backwards; }"
    )
if HOVER_HELP:
    extra_css.append(
        ".callout[data-help] { position: relative; cursor: help; }"
        ".callout[data-help]:hover::before { content: attr(data-help); position: absolute; bottom: 100%; left: 0;"
        " width: 190px; background: #172B4D; color: #FFFFFF; font-size: 12px; text-align: left;"
        " padding: 8px 10px; border-radius: 6px; z-index: 10; }"
        ".callout.right[data-help]:hover::before { left: auto; right: 0; }"
    )
extra_css.append(
    ".verdict-icon { display: inline-flex; align-items: center; justify-content: center; width: 34px; height: 34px;"
    " border: 3px solid; border-radius: 50%; font-size: 19px; margin-right: 12px; vertical-align: 4px; }"
    ".steps { display: flex; flex-wrap: wrap; gap: 14px; }"
    ".step { flex: 1 1 220px; background: #FFFFFF; border: 1px solid #E1E6EC; border-radius: 10px; padding: 24px;"
    " text-align: center; font-size: 13px; color: #64748B; }"
    ".step b { display: block; font-size: 15px; color: #172B4D; margin: 8px 0 4px 0; }"
    ".step-number { display: inline-block; width: 32px; height: 32px; line-height: 32px; border-radius: 50%;"
    " background: #172B4D; font-weight: 700; }"
    "@media (prefers-reduced-motion: reduce) { .gauge-marker, .result-row { animation: none; } }"
)
st.markdown("<style>" + "".join(extra_css) + "</style>", unsafe_allow_html=True)


# =====================================================
# HEADER
# =====================================================

st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; padding:0 0 6px 0;">
    <div>
        <div style="font-size:27px; font-weight:700; letter-spacing:0.5px; color:#172B4D;">
            DEEPFAKE DETECTION
        </div>
        <div style="font-size:12px; letter-spacing:1.5px; color:#64748B; margin-top:7px;">
            IMAGE AUTHENTICITY ANALYSIS
        </div>
    </div>
    <div style="font-size:11px; letter-spacing:1px; font-weight:600; color:#64817F; border:1px solid #DCE5E4; border-radius:5px; padding:9px 13px; background:#FFFFFF;">
        RESNET50 MODEL
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr style="margin:0;">', unsafe_allow_html=True)


# =====================================================
# PAGE INTRODUCTION AND UPLOAD
# =====================================================

st.markdown('<div class="page-heading">Image Analysis</div>', unsafe_allow_html=True)

st.markdown(
    '<div class="page-description">'
    'Upload a facial image to assess its authenticity using '
    'a deep learning-based classification model.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown('<div class="section-label">01 / IMAGE SUBMISSION</div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Select an image for analysis",
    type=["jpg", "jpeg", "png"],
    help="Supported formats: JPG, JPEG and PNG."
)

st.write("")


# =====================================================
# IMAGE PROCESSING AND PREDICTION
# =====================================================

if uploaded_file is not None:

    try:
        # Keep the original file bytes so the model decodes the file
        # in the same way as the Colab pipeline.
        file_bytes = uploaded_file.getvalue()

        pil_image = Image.open(io.BytesIO(file_bytes))
        image_format = pil_image.format or uploaded_file.type
        quality = estimate_jpeg_quality(pil_image) if image_format in ("JPEG", "MPO") else None
        image = pil_image.convert("RGB")
        width, height = image.size

        with st.spinner("Analysing image..."):
            result = predict_image(file_bytes)

        verdict = result["verdict"]
        fake_probability = result["fake_probability"]
        real_probability = result["real_probability"]
        threshold = result["threshold"]
        borderline_lower = result["borderline_lower"]

        # ---------------------------------------------
        # UPLOAD PROPERTIES
        # ---------------------------------------------

        size_kb = len(file_bytes) / 1024
        low_quality = quality is not None and quality < LOW_QUALITY_BELOW

        if quality is None:
            quality_value, quality_level = "not applicable", ""
            compression_text = "not applicable"
        else:
            if low_quality:
                quality_level = "low"
            elif quality >= HIGH_QUALITY_FROM:
                quality_level = "high"
            else:
                quality_level = "moderate"
            quality_value = f"about {quality}"
            compression_text = f"{quality_level}, no warning"

        if low_quality:
            compression_html = '<span class="warn">low. Heavy compression can reduce detection reliability.</span>'
        else:
            compression_html = compression_text

        shape_text, shape_warning = check_input_shape(width, height)
        shape_html = f'<span class="warn">{shape_text}</span>' if shape_warning else shape_text

        # ---------------------------------------------
        # VERDICT SETTINGS
        # ---------------------------------------------

        if verdict == "REAL":
            colour = "#28765D"
            summary = "No strong evidence of manipulation was found. This does not guarantee the image is authentic."
        elif verdict == "BORDERLINE":
            colour = "#8A5A0A"
            summary = f"Below the {threshold:.0%} threshold but not clearly authentic. Treat this result as inconclusive."
        else:
            colour = "#B45353"
            summary = "The model classified this image as potentially manipulated."

        # Both probabilities are always shown. The box matching a REAL or FAKE
        # result is tinted; neither is tinted for BORDERLINE.
        def probability_box(label, value, selected):
            style = f"border-color:{colour}; background:{colour}14;" if selected else ""
            return (
                f'<div class="prob-box" style="{style}"><b>{label}</b>'
                f'<div class="prob-big">{value:.2%}</div></div>'
            )

        icon_html = ""
        if SHOW_RESULT_ICON:
            if verdict == "FAKE":
                # Solid warning triangle, drawn as an image so it looks the same on every computer
                svg = (
                    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 44">'
                    f'<path d="M24 3 L45 40 H3 Z" fill="{colour}" stroke="{colour}" stroke-width="6" stroke-linejoin="round"/>'
                    '<rect x="21" y="14" width="6" height="15" rx="3" fill="#FFFFFF"/>'
                    '<circle cx="24" cy="35" r="3.5" fill="#FFFFFF"/>'
                    '</svg>'
                )
                data = base64.b64encode(svg.encode()).decode()
                icon_html = (
                    f'<img src="data:image/svg+xml;base64,{data}" alt="Warning" '
                    'style="width:40px; height:37px; margin-right:12px; vertical-align:-3px;">'
                )
            else:
                # Tick or question mark in a circle
                icon = "&#10003;" if verdict == "REAL" else "?"
                icon_html = f'<span class="verdict-icon" style="color:{colour};">{icon}</span>'

        def callout_help(text):
            return f' data-help="{text}"' if HOVER_HELP else ""

        resolution_help = callout_help("Width and height of the uploaded image in pixels.")
        file_help = callout_help("File type and size of the upload.")
        quality_help = callout_help("Estimate of the compression used when the file was last saved.")

        lower_pct = borderline_lower * 100
        threshold_pct = threshold * 100
        marker_pct = min(max(fake_probability * 100, 0), 100)

        # ---------------------------------------------
        # RESULT ROW
        # HTML lines are joined without indentation so that
        # Streamlit does not render them as a code block.
        # ---------------------------------------------

        result_html = [
            '<div class="result-row">',
            '<div class="callout-area">',
            '<div class="callout-grid">',
            '<div class="callout-side">',
            f'<div class="callout left"{resolution_help}>Resolution<b>{width} × {height} px</b><div class="arrow"></div></div>',
            '</div>',
            f'<div class="photo-frame"><img src="{image_to_data_uri(image)}" alt="Uploaded image"></div>',
            '<div class="callout-side">',
            f'<div class="callout right"{file_help}>File<b>{html.escape(image_format)}, {size_kb:.1f} KB</b><div class="arrow"></div></div>',
            f'<div class="callout right"{quality_help}>JPEG quality<b>{quality_value}</b><div class="arrow"></div>{quality_level}</div>',
            '</div>',
            '</div>',
            '<div class="callout-note">Callouts show measured properties of the upload, not the model\'s reasoning.<br>',
            f'File: {html.escape(uploaded_file.name)}. Resized to 224 × 224 pixels for model input.</div>',
            '</div>',
            f'<div class="verdict-card" style="border-color:{colour};">',
            '<div class="section-label result-heading">DETECTION RESULT</div>',
            f'<div class="verdict-title" style="color:{colour};">{icon_html}{verdict}</div>',
            '<div class="prob-boxes">',
            probability_box("Real probability", real_probability, verdict == "REAL"),
            probability_box("Fake probability", fake_probability, verdict == "FAKE"),
            '</div>',
            '<div class="gauge-title">Marker shows the fake probability</div>',
            '<div class="gauge">',
            '<div class="gauge-bar">',
            f'<div style="width:{lower_pct}%; background:#6FCF8E;"></div>',
            f'<div style="width:{threshold_pct - lower_pct}%; background:#F6BE4F;"></div>',
            f'<div style="width:{100 - threshold_pct}%; background:#EE8080;"></div>',
            '</div>',
            f'<div class="gauge-marker" style="left:{marker_pct}%;"></div>',
            '</div>',
            f'<div class="gauge-labels"><b>Real:</b> below {borderline_lower:.0%} · '
            f'<b>Borderline:</b> {borderline_lower:.0%} to below {threshold:.0%} · '
            f'<b>Fake:</b> from {threshold:.0%}</div>',
            f'<div class="verdict-text">{summary}</div>',
            f'<div class="checks"><b>Input check:</b> {shape_html}<br><b>Compression:</b> {compression_html}</div>',
            '</div>',
            '</div>',
        ]

        st.markdown("".join(result_html), unsafe_allow_html=True)

        # =================================================
        # INFORMATION SECTIONS
        # =================================================

        st.divider()

        if verdict == "FAKE":
            explanation = (
                f"The model produced a fake probability of {fake_probability:.2%}. "
                f"This value is equal to or greater than the selected decision threshold of {threshold:.0%}. "
                f"Therefore, the image was classified as FAKE."
            )
        elif verdict == "BORDERLINE":
            explanation = (
                f"The model produced a fake probability of {fake_probability:.2%}. "
                f"This value is below the decision threshold of {threshold:.0%}, so the image is not "
                f"classified as FAKE. However, it is also above {borderline_lower:.0%}, a range in which "
                f"the model is less certain. The result is therefore shown as BORDERLINE and should be "
                f"treated as inconclusive."
            )
        else:
            explanation = (
                f"The model produced a fake probability of {fake_probability:.2%}. "
                f"This value is below {borderline_lower:.0%}, well under the decision threshold of {threshold:.0%}. "
                f"Therefore, the image was classified as REAL."
            )

        # What the assessment is based on
        st.markdown(
            '<div class="info-card">'
            '<div class="info-title">What is this assessment based on?</div>'
            'The ResNet50 model analyses the pixel content of the image, resized to 224 × 224, '
            'using patterns it learned from real and fake training images. It outputs a probability, '
            'which is compared with the decision threshold. The system does not separately measure '
            'noise, blur, eye size or other named facial features, and it cannot identify which part '
            'of the image led to the result.'
            '</div>',
            unsafe_allow_html=True
        )

        # Decision explanation
        st.markdown(
            '<div class="info-card">'
            '<div class="section-label">02 / DECISION EXPLANATION</div>'
            '<div class="info-title">How was this result determined?</div>'
            f'{explanation}'
            '<div class="info-note">The decision threshold was selected using validation data during '
            'model evaluation. The borderline range is a display aid and does not change the evaluated '
            'binary decision.</div>'
            '</div>',
            unsafe_allow_html=True
        )

        # Disclaimer
        st.markdown(
            '<div class="info-card">'
            '<div class="info-title">Important notice</div>'
            'This system provides an automated prediction based on a trained deep learning model.<br><br>'
            'The result should not be considered definitive proof of image authenticity or manipulation. '
            'Detection accuracy varies by image source and manipulation type, so a REAL or BORDERLINE '
            'result does not rule out manipulation.'
            '</div>',
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error(f"Unable to process the uploaded image: {e}")

elif SHOW_STEP_GUIDE:

    steps = [
        ("Upload", "Select a JPG or PNG facial image above."),
        ("Analyse", "The model processes the image automatically."),
        ("Read the result", "Check the verdict, probabilities and notice."),
    ]
    st.markdown(
        '<div class="steps">'
        + "".join(
            f'<div class="step"><div class="step-number" style="color:#FFFFFF;">{n}</div><b>{title}</b>{text}</div>'
            for n, (title, text) in enumerate(steps, 1)
        )
        + '</div>',
        unsafe_allow_html=True
    )

else:

        st.markdown("""
    <div style="background:#FFFFFF; border:1px solid #E1E6EC; border-radius:9px; padding:45px 20px; text-align:center; margin-top:5px;">
        <div style="font-size:15px; font-weight:600; color:#172B4D;">
            No image selected
        </div>
        <div style="font-size:13px; color:#64748B; margin-top:7px;">
            Select a facial image above to begin the analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# FOOTER
# =====================================================

st.write("")
st.divider()

st.markdown("""
<div class="footer">
    DEEP LEARNING-BASED DETECTION OF DEEPFAKE FACIAL IMAGES<br><br>
    FINAL YEAR PROJECT · RESNET50 CLASSIFICATION MODEL
</div>
""", unsafe_allow_html=True)