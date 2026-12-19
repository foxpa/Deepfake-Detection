import base64
import html
import io
from pathlib import Path

import streamlit as st
from PIL import Image
from prediction import predict_image


# =====================================================
# DISPLAY SETTINGS
# =====================================================

LOW_QUALITY_BELOW = 50        # estimated JPEG quality that triggers a warning
HIGH_QUALITY_FROM = 85        # estimated JPEG quality labelled "high"
MIN_SIDE_PIXELS = 128         # shorter side below this is "very small"
MAX_ASPECT_RATIO = 1.3        # longer side / shorter side above this is "far from square"

SHOW_RESULT_ICON = True       # icon beside the verdict
SHOW_STEP_GUIDE = True        # three-step guide on the empty screen

# Example images for the "About the model" tab.
# Put one folder per dataset inside my_test/. The app uses the first image in each
# folder unless you name a file in PREFERRED_IMAGE_NAMES (use a REAL image, not a fake).
PROJECT_DIR = Path(__file__).resolve().parent
TEST_DIR = PROJECT_DIR / "my_test"

DATASET_FOLDERS = {
    "Celeb-DF": TEST_DIR / "Celeb-DF",
    "FaceForensics++": TEST_DIR / "ff++",
    "FairFace": TEST_DIR / "FairFace",
}

PREFERRED_IMAGE_NAMES = {
    "Celeb-DF": None,           # for example "id0_0006_face_350.jpg"
    "FaceForensics++": None,
    "FairFace": None,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_representative_image(folder, preferred_name=None):
    """Return the preferred image, otherwise the first supported image in the folder, or None."""
    if not folder.exists():
        return None

    if preferred_name:
        chosen = folder / preferred_name
        if chosen.is_file():
            return chosen

    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    return images[0] if images else None


# =====================================================
# FIGURES SHOWN IN THE "ABOUT THE MODEL" TAB
# These must match the thesis (Chapter 4). Change them here only.
# =====================================================

KEY_NUMBERS = [
    ("3", "datasets used"),
    ("20,000", "images in total"),
    ("78.6%", "classified correctly on unseen test images"),
    ("79.4%", "of fake test images detected"),
]

DATA_SOURCES = [
    {
        "name": "Celeb-DF",
        "short": "Celeb-DF",
        "color": "#648F8A",
        "role": "Global benchmark: face-swapped video frames",
        "real": 4000,
        "fake": 4000,
        "acc": 80.1,
        "image": find_representative_image(
            DATASET_FOLDERS["Celeb-DF"], PREFERRED_IMAGE_NAMES["Celeb-DF"]),
    },
    {
        "name": "FaceForensics++",
        "short": "FaceForensics++",
        "color": "#6B7A99",
        "role": "Global benchmark: manipulated video frames",
        "real": 4000,
        "fake": 4000,
        "acc": 68.0,
        "image": find_representative_image(
            DATASET_FOLDERS["FaceForensics++"], PREFERRED_IMAGE_NAMES["FaceForensics++"]),
    },
    {
        "name": "FairFace",
        "short": "FairFace",
        "color": "#A66A12",
        "role": "Southeast Asian faces. The fake images were generated with InSwapper",
        "real": 2000,
        "fake": 2000,
        "acc": 96.8,
        "image": find_representative_image(
            DATASET_FOLDERS["FairFace"], PREFERRED_IMAGE_NAMES["FairFace"]),
    },
]

# (condition, accuracy %, share of fake images detected %) for ResNet50, threshold 0.39
COMPRESSION = [
    ("Clean", 78.30, 82.27),
    ("JPEG Q90", 78.80, 79.73),
    ("JPEG Q70", 78.37, 74.00),
    ("JPEG Q50", 75.97, 63.40),
    ("JPEG Q30", 68.23, 41.27),
    ("WhatsApp-like", 77.97, 74.53),
    ("Telegram-like", 78.77, 79.00),
]

PLAIN_LIMITS = [
    "It checks face-swapped still photos only, and works best on a face-centred image.",
    "How well it works depends on where the image comes from. It is weakest on FaceForensics++ "
    "(about 68% correct), and the high FairFace score comes from fakes made with a single tool.",
    "Strong compression, for example after an image is shared many times, reduces the number "
    "of fakes it catches.",
    "A result is an estimate and not proof.",
]

# Standard JPEG luminance quantisation table (quality 50)
BASE_LUMA_TABLE = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]


# =====================================================
# IMAGE / INPUT HELPERS
# =====================================================

def estimate_jpeg_quality(pil_image):
    """Approximate the quality of the last JPEG save. Returns None if unavailable."""
    tables = getattr(pil_image, "quantization", None)
    if not tables or 0 not in tables:
        return None

    file_total = sum(tables[0])

    def standard_total(quality):
        scale = 5000 // quality if quality < 50 else 200 - 2 * quality
        return sum(
            min(max((v * scale + 50) // 100, 1), 255)
            for v in BASE_LUMA_TABLE
        )

    return min(
        range(1, 101),
        key=lambda q: abs(standard_total(q) - file_total)
    )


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
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{encoded}"


def dataset_image_data_uri(image_path):
    """Convert an example dataset image into an embeddable data URI."""
    if image_path is None:
        return None

    try:
        with Image.open(image_path) as source:
            preview = source.convert("RGB")
            preview.thumbnail((480, 480))
            buffer = io.BytesIO()
            preview.save(buffer, format="JPEG", quality=90)

        encoded = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/jpeg;base64,{encoded}"
    except (OSError, ValueError):
        return None


# ----- helpers for the "About the model" tab -----

def key_numbers_html(items):
    cards = "".join(
        f'<div class="key-card"><div class="key-num">{html.escape(number)}</div>'
        f'<div class="key-text">{html.escape(text)}</div></div>'
        for number, text in items
    )
    return f'<div class="key-row">{cards}</div>'


def source_tile_html(source):
    """Tile with an example image, the dataset name, what it is, and how many images were used."""
    image_uri = dataset_image_data_uri(source["image"])

    if image_uri:
        image_html = (
            f'<img class="tile-img" src="{image_uri}" '
            f'alt="Example image from {html.escape(source["name"])}">'
        )
    else:
        image_html = '<div class="tile-img tile-placeholder"><span>IMAGE</span></div>'

    return (
        '<div class="source-tile">'
        '<div class="tile-top">'
        f'{image_html}'
        '<div>'
        f'<div class="tile-name">{html.escape(source["name"])}</div>'
        f'<div class="tile-role">{html.escape(source["role"])}</div>'
        '</div></div>'
        '<div class="tile-stats">'
        f'<div><div class="tile-num">{source["real"] + source["fake"]:,}</div>'
        '<div class="mini-label">IMAGES USED</div></div>'
        '</div>'
        f'<div class="tile-split">{source["real"]:,} real · {source["fake"]:,} fake</div>'
        '</div>'
    )


def hbar_html(label, value, colour, strong=False):
    weight = "font-weight:700;" if strong else ""
    return (
        '<div class="hbar">'
        f'<div class="hbar-label" style="{weight}">{html.escape(label)}</div>'
        '<div class="hbar-track light">'
        f'<div style="width:{value}%;background:{colour};height:100%;border-radius:4px;"></div>'
        '</div>'
        f'<div class="hbar-value" style="{weight}">{value:.1f}%</div>'
        '</div>'
    )


def performance_html(sources):
    rows = [hbar_html("All test images", 78.6, "#172B4D", strong=True)]
    for source in sorted(sources, key=lambda item: -item["acc"]):
        rows.append(hbar_html(source["short"], source["acc"], source["color"]))
    return "".join(rows)


def compression_chart_html(data):
    """One bar per condition: the share of fake images detected."""
    groups = []
    for label, _accuracy, recall in data:
        groups.append(
            '<div class="cgroup"><div class="cbars">'
            f'<div class="cbar" style="height:{recall}%;background:#D9A441;">'
            f'<span>{recall:.0f}%</span></div>'
            f'</div><div class="clabel">{html.escape(label)}</div></div>'
        )
    return '<div class="cchart single">' + "".join(groups) + '</div>'


# =====================================================
# STREAMLIT PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Deepfake Detection System",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp { background-color: #F7F8FA; color: #263238; }
.block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #172B4D !important; }
p, label, span { color: #263238; }

.page-heading { font-size:29px; font-weight:650; color:#172B4D; margin:8px 0 5px; }
.page-description { font-size:14px; color:#64748B; margin-bottom:24px; }
.section-label { font-size:11px; font-weight:700; letter-spacing:1.2px; color:#64817F; margin-bottom:12px; }

.result-row { display:flex; flex-wrap:wrap; gap:32px; align-items:center; margin-bottom:8px; }
.callout-area { flex:1 1 460px; }
.callout-grid { display:grid; grid-template-columns:1fr minmax(160px,240px) 1fr; align-items:stretch; }
.photo-frame { background:#FFFFFF; border:1px solid #CBD5E1; aspect-ratio:1/1; display:flex; align-items:center; justify-content:center; overflow:hidden; }
.photo-frame img { width:100%; height:100%; object-fit:contain; }
.callout-side { display:flex; flex-direction:column; justify-content:space-around; }
.callout { font-size:12px; color:#64748B; line-height:1.5; }
.callout b { display:block; color:#172B4D; font-size:13px; }
.callout.left { text-align:left; padding-right:4px; }
.callout.right { text-align:right; padding-left:4px; }
.arrow { position:relative; height:1px; background:#64748B; margin:3px 0; }
.arrow:after { content:""; position:absolute; top:-3px; width:6px; height:6px; border-top:1px solid #64748B; border-right:1px solid #64748B; }
.left .arrow:after { left:0; transform:rotate(-135deg); }
.right .arrow:after { right:0; transform:rotate(45deg); }
.callout-note { font-size:12px; color:#94A3B8; margin-top:18px; line-height:1.6; }

.verdict-card { flex:1 1 380px; background:#FFFFFF; border:2px solid; border-radius:14px; padding:24px 28px; }
.result-heading { font-size:13px; font-weight:800; color:#172B4D; }
.verdict-title { font-size:31px; font-weight:700; margin:2px 0 6px; }
.verdict-icon { display:inline-flex; align-items:center; justify-content:center; width:34px; height:34px; border:3px solid; border-radius:50%; font-size:19px; margin-right:12px; vertical-align:4px; }
.verdict-text { font-size:15px; color:#475569; line-height:1.6; margin-top:14px; }
.prob-boxes { display:flex; gap:12px; margin-top:12px; }
.prob-box { flex:1; border:2px solid #E1E6EC; border-radius:10px; padding:10px 14px; font-size:13px; }
.gauge-title { font-size:12px; color:#64748B; margin-top:16px; }
.prob-big { font-size:28px; font-weight:700; color:#172B4D; }
.gauge { position:relative; padding-bottom:20px; margin-top:8px; }
.gauge-bar { display:flex; height:14px; border-radius:7px; overflow:hidden; }
.gauge-marker { position:absolute; top:14px; width:3px; height:18px; background:#111827; transform:translateX(-50%); }
.gauge-labels { font-size:12px; color:#475569; line-height:1.7; }
.checks { border-top:1px solid #E1E6EC; margin-top:14px; padding-top:14px; font-size:14px; color:#475569; line-height:1.8; }
.warn { color:#A66A12; font-weight:600; }

.info-card { background:#FFFFFF; border:1px solid #E1E6EC; border-radius:12px; padding:18px 22px; margin-top:14px; font-size:14px; color:#334155; line-height:1.7; }
.info-title { font-size:17px; font-weight:650; color:#172B4D; margin-bottom:6px; }
.info-note { font-size:12px; color:#64748B; margin-top:10px; }
.footer { text-align:center; color:#94A3B8; font-size:11px; letter-spacing:.5px; padding-top:20px; }
[data-testid="stFileUploader"] { background:#FFFFFF; border:1px dashed #B8C5D1; border-radius:8px; padding:12px; }
hr { border-color:#E1E6EC; }
.stTabs [data-baseweb="tab-list"] { gap:28px; }
.stTabs [data-baseweb="tab"] p { font-size:14px; font-weight:600; color:#64748B; }
.stTabs [aria-selected="true"] p { color:#172B4D; }

.key-row { display:flex; flex-wrap:wrap; gap:14px; margin-bottom:8px; }
.key-card { flex:1 1 200px; background:#FFFFFF; border:1px solid #E1E6EC; border-radius:12px; padding:18px 20px; }
.key-num { font-size:30px; font-weight:700; color:#172B4D; }
.key-text { font-size:13px; color:#64748B; margin-top:2px; line-height:1.5; }

.tile-img { width:80px; height:80px; border-radius:8px; flex:none; object-fit:cover; border:1px solid #E1E6EC; background:#EEF2F6; }
.tile-placeholder { display:flex; align-items:center; justify-content:center; color:#94A3B8; font-size:10px; font-weight:700; }
.source-row { display:flex; flex-wrap:wrap; gap:14px; margin-bottom:6px; }
.source-tile { flex:1 1 260px; background:#FFFFFF; border:1px solid #E1E6EC; border-radius:12px; padding:18px 20px; }
.tile-top { display:flex; gap:14px; align-items:flex-start; min-height:88px; }
.tile-name { font-size:16px; font-weight:700; color:#172B4D; }
.tile-role { font-size:12px; color:#64748B; line-height:1.5; margin-top:2px; }
.tile-stats { display:flex; gap:28px; margin-top:16px; }
.tile-num { font-size:24px; font-weight:700; color:#172B4D; }
.mini-label { font-size:11px; letter-spacing:.8px; color:#64748B; font-weight:600; }
.tile-split { font-size:12px; color:#475569; margin-top:10px; }

.hbar { display:flex; align-items:center; gap:12px; margin:10px 0; }
.hbar-label { width:130px; font-size:13px; color:#334155; flex:none; }
.hbar-track { flex:1; display:flex; height:26px; background:#EEF2F6; }
.hbar-track.light { border-radius:4px; height:20px; }
.hbar-value { width:52px; font-size:13px; color:#172B4D; text-align:right; flex:none; }
.cchart { display:flex; align-items:flex-end; gap:10px; height:230px; border-bottom:1px solid #CBD5E1; padding-top:22px; margin:8px 0 40px; }
.cgroup { flex:1; height:100%; display:flex; flex-direction:column; justify-content:flex-end; align-items:center; position:relative; }
.cbars { display:flex; align-items:flex-end; gap:5px; width:100%; justify-content:center; height:100%; }
.cbar { width:26px; border-radius:4px 4px 0 0; position:relative; }
.cchart.single .cbar { width:44px; }
.cbar span { position:absolute; top:-17px; left:50%; transform:translateX(-50%); font-size:11px; color:#334155; }
.clabel { position:absolute; bottom:-24px; font-size:11px; color:#475569; white-space:nowrap; }
.limits { margin:0; padding-left:18px; font-size:13px; color:#475569; line-height:1.7; }
.limits li { margin-bottom:4px; }
.chart-note { font-size:12px; color:#94A3B8; margin-top:30px; line-height:1.6; }

.steps { display:flex; flex-wrap:wrap; gap:14px; }
.step { flex:1 1 220px; background:#FFFFFF; border:1px solid #E1E6EC; border-radius:10px; padding:24px; text-align:center; font-size:13px; color:#64748B; }
.step b { display:block; font-size:15px; color:#172B4D; margin:8px 0 4px; }
.step-number { display:inline-block; width:32px; height:32px; line-height:32px; border-radius:50%; background:#172B4D; color:#FFFFFF; font-weight:700; }
@keyframes fade-up { from { opacity:0; transform:translateY(10px); } }
.result-row { animation:fade-up .6s ease-out backwards; }
@media (prefers-reduced-motion:reduce) { .result-row { animation:none; } }
</style>
""", unsafe_allow_html=True)


# =====================================================
# HEADER AND TABS
# =====================================================

st.markdown("""
<div style="display:flex;justify-content:space-between;align-items:center;padding:24px 0 6px;">
  <div>
    <div style="font-size:27px;font-weight:700;letter-spacing:.5px;color:#172B4D;">
      DEEPFAKE DETECTION
    </div>
    <div style="font-size:12px;letter-spacing:1.5px;color:#64748B;margin-top:7px;">
      IMAGE AUTHENTICITY ANALYSIS
    </div>
  </div>
  <div style="font-size:11px;letter-spacing:1px;font-weight:600;color:#64817F;
       border:1px solid #DCE5E4;border-radius:5px;padding:9px 13px;background:#FFFFFF;">
    RESNET50 MODEL
  </div>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr style="margin:0 0 8px;">', unsafe_allow_html=True)

tab_analyse, tab_about = st.tabs(["Analyse", "About the model"])


# =====================================================
# ANALYSE TAB
# =====================================================

with tab_analyse:
    st.markdown('<div class="page-heading">Image Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">Upload a facial image to assess its authenticity using '
        'a deep learning-based classification model.</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="section-label">01 / IMAGE SUBMISSION</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Select an image for analysis",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG.",
    )

    st.write("")

    if uploaded_file is not None:
        try:
            file_bytes = uploaded_file.getvalue()
            pil_image = Image.open(io.BytesIO(file_bytes))
            image_format = pil_image.format or uploaded_file.type
            quality = (
                estimate_jpeg_quality(pil_image)
                if image_format in ("JPEG", "MPO") else None
            )
            image = pil_image.convert("RGB")
            width, height = image.size

            with st.spinner("Analysing image..."):
                result = predict_image(file_bytes)

            verdict = result["verdict"]
            fake_probability = result["fake_probability"]
            real_probability = result["real_probability"]
            threshold = result["threshold"]
            borderline_lower = result["borderline_lower"]

            size_kb = len(file_bytes) / 1024
            low_quality = quality is not None and quality < LOW_QUALITY_BELOW

            if quality is None:
                quality_value = "not applicable"
                quality_level = ""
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
                compression_html = (
                    '<span class="warn">low. Heavy compression can reduce '
                    'detection reliability.</span>'
                )
            else:
                compression_html = compression_text

            shape_text, shape_warning = check_input_shape(width, height)
            shape_html = (
                f'<span class="warn">{shape_text}</span>'
                if shape_warning else shape_text
            )

            if verdict == "REAL":
                colour = "#28765D"
                summary = (
                    "No strong evidence of manipulation was found. "
                    "This does not guarantee the image is authentic."
                )
            elif verdict == "BORDERLINE":
                colour = "#8A5A0A"
                summary = (
                    f"Below the {threshold:.0%} threshold but not clearly authentic. "
                    "Treat this result as inconclusive."
                )
            else:
                colour = "#B45353"
                summary = "The model classified this image as potentially manipulated."

            def probability_box(label, value, selected):
                style = (
                    f"border-color:{colour};background:{colour}14;"
                    if selected else ""
                )
                return (
                    f'<div class="prob-box" style="{style}"><b>{label}</b>'
                    f'<div class="prob-big">{value:.2%}</div></div>'
                )

            icon_html = ""
            if SHOW_RESULT_ICON:
                if verdict == "FAKE":
                    svg = (
                        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 44">'
                        f'<path d="M24 3 L45 40 H3 Z" fill="{colour}" stroke="{colour}" '
                        'stroke-width="6" stroke-linejoin="round"/>'
                        '<rect x="21" y="14" width="6" height="15" rx="3" fill="#FFFFFF"/>'
                        '<circle cx="24" cy="35" r="3.5" fill="#FFFFFF"/>'
                        '</svg>'
                    )
                    data = base64.b64encode(svg.encode()).decode()
                    icon_html = (
                        f'<img src="data:image/svg+xml;base64,{data}" alt="Warning" '
                        'style="width:40px;height:37px;margin-right:12px;vertical-align:-3px;">'
                    )
                else:
                    icon = "&#10003;" if verdict == "REAL" else "?"
                    icon_html = (
                        f'<span class="verdict-icon" style="color:{colour};">{icon}</span>'
                    )

            lower_pct = borderline_lower * 100
            threshold_pct = threshold * 100
            marker_pct = min(max(fake_probability * 100, 0), 100)

            # HTML lines are joined without indentation so that Streamlit
            # does not render them as a code block.
            result_html = [
                '<div class="result-row">',
                '<div class="callout-area"><div class="callout-grid">',
                '<div class="callout-side">',
                f'<div class="callout left">Resolution<b>{width} × {height} px</b>'
                '<div class="arrow"></div></div>',
                '</div>',
                f'<div class="photo-frame"><img src="{image_to_data_uri(image)}" '
                'alt="Uploaded image"></div>',
                '<div class="callout-side">',
                f'<div class="callout right">File<b>{html.escape(str(image_format))}, '
                f'{size_kb:.1f} KB</b><div class="arrow"></div></div>',
                f'<div class="callout right">JPEG quality<b>{quality_value}</b>'
                f'<div class="arrow"></div>{quality_level}</div>',
                '</div></div>',
                '<div class="callout-note">Callouts show measured properties of the upload, '
                'not the model\'s reasoning.<br>',
                f'File: {html.escape(uploaded_file.name)}. '
                'Resized to 224 × 224 pixels for model input.</div></div>',
                f'<div class="verdict-card" style="border-color:{colour};">',
                '<div class="section-label result-heading">DETECTION RESULT</div>',
                f'<div class="verdict-title" style="color:{colour};">{icon_html}{verdict}</div>',
                '<div class="prob-boxes">',
                probability_box("Real probability", real_probability, verdict == "REAL"),
                probability_box("Fake probability", fake_probability, verdict == "FAKE"),
                '</div>',
                '<div class="gauge-title">Marker shows the fake probability</div>',
                '<div class="gauge"><div class="gauge-bar">',
                f'<div style="width:{lower_pct}%;background:#6FCF8E;"></div>',
                f'<div style="width:{threshold_pct - lower_pct}%;background:#F6BE4F;"></div>',
                f'<div style="width:{100 - threshold_pct}%;background:#EE8080;"></div>',
                '</div>',
                f'<div class="gauge-marker" style="left:{marker_pct}%;"></div></div>',
                f'<div class="gauge-labels"><b>Real:</b> below {borderline_lower:.0%} · '
                f'<b>Borderline:</b> {borderline_lower:.0%} to below {threshold:.0%} · '
                f'<b>Fake:</b> from {threshold:.0%}</div>',
                f'<div class="verdict-text">{summary}</div>',
                f'<div class="checks"><b>Input check:</b> {shape_html}<br>'
                f'<b>Compression:</b> {compression_html}</div>',
                '</div></div>',
            ]

            st.markdown("".join(result_html), unsafe_allow_html=True)
            st.divider()

            if verdict == "FAKE":
                explanation = (
                    f"The model produced a fake probability of {fake_probability:.2%}. "
                    f"This value is equal to or greater than the selected decision "
                    f"threshold of {threshold:.0%}. Therefore, the image was classified as FAKE."
                )
            elif verdict == "BORDERLINE":
                explanation = (
                    f"The model produced a fake probability of {fake_probability:.2%}. "
                    f"This value is below the decision threshold of {threshold:.0%}, so the "
                    f"image is not classified as FAKE. However, it is also above "
                    f"{borderline_lower:.0%}, a range in which the model is less certain. "
                    "The result is therefore shown as BORDERLINE and should be treated as inconclusive."
                )
            else:
                explanation = (
                    f"The model produced a fake probability of {fake_probability:.2%}. "
                    f"This value is below {borderline_lower:.0%}, well under the decision "
                    f"threshold of {threshold:.0%}. Therefore, the image was classified as REAL."
                )

            st.markdown(
                '<div class="info-card"><div class="info-title">'
                'What is this assessment based on?</div>'
                'The ResNet50 model analyses the pixel content of the image, resized to 224 × 224, '
                'using patterns it learned from real and fake training images. It outputs a probability, '
                'which is compared with the decision threshold. The system does not separately measure '
                'noise, blur, eye size or other named facial features, and it cannot identify which part '
                'of the image led to the result.</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="info-card"><div class="section-label">'
                '02 / DECISION EXPLANATION</div>'
                '<div class="info-title">How was this result determined?</div>'
                f'{explanation}'
                '<div class="info-note">The decision threshold was selected using validation data '
                'during model evaluation. The borderline range is a display aid and does not change '
                'the evaluated binary decision.</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="info-card"><div class="info-title">Important notice</div>'
                'This system provides an automated prediction based on a trained deep learning model.'
                '<br><br>The result should not be considered definitive proof of image authenticity '
                'or manipulation. Detection accuracy varies by image source and manipulation type, '
                'so a REAL or BORDERLINE result does not rule out manipulation.</div>',
                unsafe_allow_html=True,
            )

        except Exception as error:
            st.error(f"Unable to process the uploaded image: {error}")

    elif SHOW_STEP_GUIDE:
        steps = [
            ("Upload", "Select a JPG or PNG facial image above."),
            ("Analyse", "The model processes the image automatically."),
            ("Read the result", "Check the verdict, probabilities and notice."),
        ]

        st.markdown(
            '<div class="steps">'
            + "".join(
                f'<div class="step"><div class="step-number">{number}</div>'
                f'<b>{title}</b>{description}</div>'
                for number, (title, description) in enumerate(steps, 1)
            )
            + '</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown("""
        <div style="background:#FFFFFF;border:1px solid #E1E6EC;border-radius:9px;
                    padding:45px 20px;text-align:center;margin-top:5px;">
          <div style="font-size:15px;font-weight:600;color:#172B4D;">No image selected</div>
          <div style="font-size:13px;color:#64748B;margin-top:7px;">
            Select a facial image above to begin the analysis.
          </div>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# ABOUT THE MODEL TAB
# =====================================================

with tab_about:
    st.markdown('<div class="page-heading">About the model</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-description">A ResNet50 model, pretrained on general images and then '
        'trained on real and fake faces. This page shows what it learned from, how well it works, '
        'and where it struggles.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(key_numbers_html(KEY_NUMBERS), unsafe_allow_html=True)

    st.write("")
    st.markdown('<div class="section-label">01 / WHAT IT LEARNED FROM</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="source-row">'
        + "".join(source_tile_html(source) for source in DATA_SOURCES)
        + '</div>',
        unsafe_allow_html=True,
    )

    missing_images = [s["name"] for s in DATA_SOURCES if s["image"] is None]
    if missing_images:
        st.caption(
            "No example image was found for: " + ", ".join(missing_images)
            + ". Check that each dataset folder inside my_test contains a JPG, PNG or WEBP image."
        )

    st.markdown(
        '<div class="info-note">Example images from each dataset. About 70% of the images were used '
        'for training, 15% for validation and 15% for testing, so the model was scored on images '
        'it had not seen.</div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown('<div class="section-label">02 / HOW WELL DOES IT WORK?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-card"><div class="info-title">'
        'Share of test images classified correctly</div>'
        + performance_html(DATA_SOURCES)
        + '<div class="info-note">It works best on FairFace, moderately on Celeb-DF and least well on '
        'FaceForensics++. The FairFace fakes were made with a single tool, so that high score should '
        'not be read as general ability.</div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown(
        '<div class="section-label">03 / WHAT HAPPENS WHEN IMAGES ARE COMPRESSED?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="info-card"><div class="info-title">'
        'Share of fake images detected</div>'
        + compression_chart_html(COMPRESSION)
        + '<div class="chart-note">Test images were re-saved with lower JPEG quality or with settings '
        'that imitate WhatsApp and Telegram. Overall accuracy stays close to 78% until strong '
        'compression, but fewer fake images are caught. The platform settings are estimates, '
        'not measurements of the real apps.</div></div>',
        unsafe_allow_html=True,
    )

    st.write("")
    st.markdown('<div class="section-label">04 / LIMITS IN PLAIN WORDS</div>', unsafe_allow_html=True)
    limits_html = "".join(f"<li>{html.escape(item)}</li>" for item in PLAIN_LIMITS)
    st.markdown(
        f'<div class="info-card"><ul class="limits">{limits_html}</ul></div>',
        unsafe_allow_html=True,
    )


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