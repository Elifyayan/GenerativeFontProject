import os
import io
import zipfile
import cv2
import torch
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from PIL import Image

import torch.nn as nn

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


# =========================
# CONFIG
# =========================

st.set_page_config(
    page_title="AI Handwriting Generator",
    layout="wide"
)

# =========================
# PROFESSIONAL DARK UI
# =========================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at top left, rgba(124,58,237,0.20), transparent 35%),
        radial-gradient(circle at top right, rgba(37,99,235,0.18), transparent 35%),
        linear-gradient(135deg, #020617 0%, #0f172a 50%, #111827 100%);
    color: #f8fafc;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 4rem;
    max-width: 1550px;
}

h1, h2, h3 {
    color: #ffffff !important;
    font-weight: 900 !important;
}

p, label, span {
    color: #dbeafe !important;
}

/* Hero card */
.hero-card {
    padding: 38px 42px;
    border-radius: 28px;
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.12);
    box-shadow: 0 24px 80px rgba(0,0,0,0.35);
    margin-bottom: 38px;
}

.hero-title {
    font-size: 68px;
    line-height: 1.05;
    font-weight: 950;
    letter-spacing: -3px;
    margin-bottom: 18px;
    background: linear-gradient(90deg,#ffffff,#93c5fd,#8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 22px;
    line-height: 1.7;
    color: #cbd5e1 !important;
    max-width: 980px;
    margin-bottom: 26px;
}

.step-row {
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
}

.step-pill {
    padding: 10px 16px;
    border-radius: 999px;
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    color: #e0f2fe;
    font-weight: 700;
}

/* Section title */
.section-title {
    font-size: 30px;
    font-weight: 900;
    color: white;
    margin-top: 28px;
    margin-bottom: 18px;
}

/* Uploader card */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 24px;
    padding: 20px;
    box-shadow: 0 12px 38px rgba(0,0,0,0.28);
}

/* Inner uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 18px !important;
    padding: 30px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #ffffff !important;
    color: #020617 !important;
    border: 1px solid #94a3b8 !important;
    border-radius: 14px !important;
    font-weight: 800 !important;
    padding: 12px 22px !important;
}

[data-testid="stFileUploaderDropzone"] svg,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p,
[data-testid="stFileUploader"] small {
    color: #020617 !important;
    fill: #020617 !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, #7c3aed, #2563eb);
    color: white !important;
    border: none;
    border-radius: 18px;
    padding: 0.85rem 1.4rem;
    font-weight: 900;
    font-size: 1rem;
    box-shadow: 0 12px 34px rgba(37,99,235,0.35);
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    background: linear-gradient(135deg, #8b5cf6, #3b82f6);
    box-shadow: 0 16px 42px rgba(59,130,246,0.45);
}

/* Result preview */
[data-testid="stPyplot"] {
    background: #ffffff;
    border-radius: 26px;
    padding: 20px;
    box-shadow: 0 18px 60px rgba(0,0,0,0.35);
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 18px;
    border: none;
}

/* Hide Streamlit footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================
# DEVICE
# =========================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

characters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# =========================
# MODEL
# =========================

class StyleEncoder(nn.Module):

    def __init__(self, style_channels=4, style_dim=256):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(style_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.AdaptiveAvgPool2d(1)
        )

        self.fc = nn.Linear(512, style_dim)

    def forward(self, style_imgs):

        x = self.encoder(style_imgs)

        x = x.view(x.size(0), -1)

        return self.fc(x)


class FontGenerator(nn.Module):

    def __init__(
        self,
        num_chars=26,
        style_dim=256,
        char_dim=128,
        latent_dim=384
    ):

        super().__init__()

        self.style_encoder = StyleEncoder(
            4,
            style_dim
        )

        self.char_embedding = nn.Embedding(
            num_chars,
            char_dim
        )

        self.fc = nn.Linear(
            style_dim + char_dim,
            latent_dim * 4 * 4
        )

        self.decoder = nn.Sequential(

            nn.ConvTranspose2d(
                latent_dim,
                512,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                512,
                256,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                256,
                128,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                128,
                64,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                64,
                32,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(
                32,
                1,
                4,
                2,
                1
            ),

            nn.Tanh()
        )

    def forward(self, style_imgs, char_labels):

        style_vec = self.style_encoder(style_imgs)

        char_vec = self.char_embedding(char_labels)

        z = torch.cat([style_vec, char_vec], dim=1)

        x = self.fc(z)

        x = x.view(x.size(0), -1, 4, 4)

        return self.decoder(x)


# =========================
# IMAGE PREPROCESS
# =========================

def crop_and_center_character(
    img,
    output_size=(256, 256),
    padding=25
):

    mask = img < 250

    coords = np.argwhere(mask)

    if coords.size == 0:
        return cv2.resize(img, output_size)

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0)

    cropped = img[y0:y1+1, x0:x1+1]

    h, w = cropped.shape

    scale = (
        output_size[0] - 2 * padding
    ) / max(h, w)

    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(
        cropped,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.ones(
        output_size,
        dtype=np.uint8
    ) * 255

    x = (output_size[0] - new_w) // 2
    y = (output_size[1] - new_h) // 2

    canvas[y:y+new_h, x:x+new_w] = resized

    return canvas


def preprocess_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file).convert("L")

    img = np.array(image)

    _, img = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    img = crop_and_center_character(img)

    img = cv2.GaussianBlur(img, (3, 3), 0)

    _, img = cv2.threshold(
        img,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    img = img.astype(np.float32)

    img = (img / 127.5) - 1.0

    return img


# =========================
# CLEAN GENERATED
# =========================

def clean_generated_image(img):

    img = ((img + 1) * 127.5).astype(np.uint8)

    img = cv2.medianBlur(img, 3)

    _, img = cv2.threshold(
        img,
        180,
        255,
        cv2.THRESH_BINARY
    )

    inv = 255 - img

    kernel = np.ones((1,1), np.uint8)

    inv = cv2.morphologyEx(
        inv,
        cv2.MORPH_OPEN,
        kernel
    )

    img = 255 - inv

    return img


# =========================
# EXPORT HELPERS
# =========================

def image_to_png_bytes(img):

    buffer = io.BytesIO()

    Image.fromarray(img).save(
        buffer,
        format="PNG"
    )

    buffer.seek(0)

    return buffer


def create_zip_from_results(results):

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as zip_file:

        for i, img in enumerate(results):

            char = characters[i]

            png_buffer = image_to_png_bytes(img)

            zip_file.writestr(
                f"{char}.png",
                png_buffer.getvalue()
            )

    zip_buffer.seek(0)

    return zip_buffer


# =========================
# TTF EXPORT
# =========================

def create_ttf_font_bytes(results):

    buffer = io.BytesIO()

    glyph_order = [".notdef", "space"] + list(characters)

    fb = FontBuilder(1024, isTTF=True)

    fb.setupGlyphOrder(glyph_order)

    glyphs = {}
    metrics = {}

    # .notdef
    pen = TTGlyphPen(None)

    pen.moveTo((100, 0))
    pen.lineTo((100, 700))
    pen.lineTo((700, 700))
    pen.lineTo((700, 0))
    pen.closePath()

    glyphs[".notdef"] = pen.glyph()

    metrics[".notdef"] = (800, 0)

    # space
    pen = TTGlyphPen(None)

    glyphs["space"] = pen.glyph()

    metrics["space"] = (400, 0)

    for i, char in enumerate(characters):

        img = results[i]

        mask = (img < 128).astype(np.uint8) * 255

        kernel = np.ones((1,1), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        coords = np.argwhere(mask > 0)

        pen = TTGlyphPen(None)

        if coords.size > 0:

            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0)

            cropped = mask[y0:y1+1, x0:x1+1]

            cropped = cv2.flip(cropped, 0)

            h, w = cropped.shape

            scale = 700 / max(h, w)

            offset_x = 100
            offset_y = 80

            contours, hierarchy = cv2.findContours(
                cropped,
                cv2.RETR_TREE,
                cv2.CHAIN_APPROX_NONE
            )

            if hierarchy is not None:

                hierarchy = hierarchy[0]

                for idx, contour in enumerate(contours):

                    epsilon = 2.0

                    approx = cv2.approxPolyDP(
                        contour,
                        epsilon,
                        True
                    )

                    if len(approx) < 3:
                        continue

                    points = []

                    for p in approx:

                        x, y = p[0]

                        fx = int(offset_x + x * scale)

                        fy = int(offset_y + y * scale)

                        points.append((fx, fy))

                    parent = hierarchy[idx][3]

                    if parent != -1:
                        points = points[::-1]

                    pen.moveTo(points[0])

                    for point in points[1:]:
                        pen.lineTo(point)

                    pen.closePath()

            glyphs[char] = pen.glyph()

            advance_width = int(w * scale + 200)

            advance_width = max(
                500,
                min(1000, advance_width)
            )

            metrics[char] = (advance_width, 0)

        else:

            glyphs[char] = pen.glyph()

            metrics[char] = (700, 0)

    fb.setupCharacterMap({
        32: "space",
        **{ord(c): c for c in characters},
        **{ord(c.lower()): c for c in characters}
    })

    fb.setupGlyf(glyphs)

    fb.setupHorizontalMetrics(metrics)

    fb.setupHorizontalHeader(
        ascent=900,
        descent=-200
    )

    fb.setupNameTable({
        "familyName": "AI Handwriting Font",
        "styleName": "Regular",
        "uniqueFontIdentifier": "AIHandwritingFont-Regular",
        "fullName": "AI Handwriting Font Regular",
        "psName": "AIHandwritingFont-Regular",
        "version": "Version 1.0",
    })

    fb.setupOS2(
        sTypoAscender=900,
        sTypoDescender=-200,
        usWinAscent=900,
        usWinDescent=200
    )

    fb.setupPost()

    fb.save(buffer)

    buffer.seek(0)

    return buffer.getvalue()


# =========================
# LOAD MODEL
# =========================

@st.cache_resource
def load_model():

    model = FontGenerator(
        num_chars=26
    ).to(device)

    model_path = "font_generator.pth"

    if not os.path.exists(model_path):

        st.error(
            "font_generator.pth not found."
        )

        return None

    state_dict = torch.load(
        model_path,
        map_location=device
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# =========================
# GENERATE ALPHABET
# =========================

def generate_alphabet(model, uploaded_files):

    style_imgs = []

    for char in "ABCD":

        img = preprocess_uploaded_image(
            uploaded_files[char]
        )

        img = torch.from_numpy(img).float().unsqueeze(0)

        style_imgs.append(img)

    style_tensor = torch.cat(
        style_imgs,
        dim=0
    ).unsqueeze(0).to(device)

    results = []

    with torch.no_grad():

        for i, char in enumerate(characters):

            label = torch.tensor(
                [i],
                dtype=torch.long
            ).to(device)

            output = model(style_tensor, label)

            output = output.squeeze().cpu().numpy()

            output = clean_generated_image(output)

            results.append(output)

    return results


# =========================
# UI
# =========================

st.title("AI Handwriting Generator")

st.write(
    "Create a complete AI-generated handwriting font "
    "from only a few reference characters uploaded by the user. "
)

model = load_model()

st.subheader("1. Upload Letters")

col1, col2, col3, col4 = st.columns(4)

uploaded_files = {}

with col1:

    uploaded_files["A"] = st.file_uploader(
        "Letter A",
        type=["png", "jpg", "jpeg"],
        key="A"
    )

with col2:

    uploaded_files["B"] = st.file_uploader(
        "Letter B",
        type=["png", "jpg", "jpeg"],
        key="B"
    )

with col3:

    uploaded_files["C"] = st.file_uploader(
        "Letter C",
        type=["png", "jpg", "jpeg"],
        key="C"
    )

with col4:

    uploaded_files["D"] = st.file_uploader(
        "Letter D",
        type=["png", "jpg", "jpeg"],
        key="D"
    )


if st.button("Generate Alphabet"):

    if model is None:
        st.stop()

    if any(
        uploaded_files[ch] is None
        for ch in "ABCD"
    ):

        st.warning(
            "Please upload all A, B, C and D letters."
        )

        st.stop()

    with st.spinner("Generating alphabet..."):

        results = generate_alphabet(
            model,
            uploaded_files
        )

    st.session_state["results"] = results


if "results" in st.session_state:

    results = st.session_state["results"]

    st.subheader("2. Generated Alphabet")

    fig, axes = plt.subplots(
        2,
        13,
        figsize=(18, 5)
    )

    for i, ax in enumerate(axes.flat):

        ax.imshow(
            results[i],
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(characters[i])

        ax.axis("off")

    st.pyplot(fig)

    # =========================
    # ZIP EXPORT
    # =========================

    st.subheader("3. Export")

    zip_buffer = create_zip_from_results(results)

    st.download_button(
        label="Download Full Alphabet ZIP",
        data=zip_buffer,
        file_name="generated_alphabet.zip",
        mime="application/zip"
    )

    st.write(
        "Download letters individually as PNG:"
    )

    cols = st.columns(13)

    for i, img in enumerate(results):

        char = characters[i]

        png_buffer = image_to_png_bytes(img)

        with cols[i % 13]:

            st.download_button(
                label=f"{char}.png",
                data=png_buffer,
                file_name=f"{char}.png",
                mime="image/png",
                key=f"download_{char}"
            )

    # =========================
    # TTF EXPORT
    # =========================

    st.subheader("4. TTF Font Export")

    if st.button("Create TTF Font"):

        font_bytes = create_ttf_font_bytes(results)

        st.download_button(
            label="Download TTF Font",
            data=font_bytes,
            file_name="AIHandwritingFont.ttf",
            mime="application/x-font-ttf"
        )