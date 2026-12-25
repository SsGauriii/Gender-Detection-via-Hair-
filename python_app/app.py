"""
app.py — HairLogic Lab Streamlit GUI (styled to match the scientific workbench).

Deploy directly to Streamlit Community Cloud or Hugging Face Spaces:
  streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict

import streamlit as st
from PIL import Image, ImageDraw

from inference import HairLogicPredictor
from utils import apply_conditional_logic, draw_detection_overlay

st.set_page_config(
    page_title="HairLogic Lab — Long Hair Identification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

WEIGHTS_PATH = Path("checkpoints/hairlogic_multitask.pth")
SAMPLES_DIR = Path("samples")

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #F6F7F8;
    color: #18181B;
}

.stApp {
    background-color: #F6F7F8;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1320px;
}

/* Lab header bar */
.hl-header {
    border-bottom: 1px solid #E4E6E9;
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
    display: flex;
    flex-wrap: wrap;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
}
.hl-brand {
    font-size: 1.6rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #18181B;
    margin: 0;
    line-height: 1.2;
}
.hl-sub {
    font-size: 0.82rem;
    color: #71717A;
    margin: 0.35rem 0 0 0;
    max-width: 680px;
    line-height: 1.5;
}
.hl-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #71717A;
}

/* Crisp flat bordered panels */
.hl-panel {
    background: #FFFFFF;
    border: 1px solid #E4E6E9;
    padding: 1.15rem 1.25rem;
    margin-bottom: 1rem;
}
.hl-panel-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #18181B;
    border-bottom: 1px solid #F0F1F3;
    padding-bottom: 0.65rem;
    margin-bottom: 0.9rem;
    display: flex;
    justify-content: space-between;
    align-items: baseline;
}
.hl-panel-kicker {
    font-size: 0.72rem;
    font-weight: 400;
    color: #71717A;
}

/* Intermediate metrics row */
.hl-metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0;
}
.hl-metric {
    padding: 0 0.85rem;
    border-left: 1px solid #E4E6E9;
}
.hl-metric:first-child {
    padding-left: 0;
    border-left: none;
}
.hl-metric-label {
    font-size: 0.7rem;
    color: #71717A;
    margin-bottom: 0.25rem;
}
.hl-metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.65rem;
    font-weight: 600;
    color: #18181B;
    line-height: 1.15;
}
.hl-metric-unit {
    font-size: 0.75rem;
    font-weight: 400;
    color: #71717A;
    margin-left: 0.2rem;
}
.hl-metric-conf {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #71717A;
    margin-top: 0.25rem;
}

/* Age gate bar */
.hl-scale-wrap {
    margin-top: 1.1rem;
    padding-top: 0.9rem;
    border-top: 1px solid #F0F1F3;
}
.hl-scale-track {
    position: relative;
    height: 22px;
    width: 100%;
    background: #F0F1F3;
    margin-top: 0.4rem;
}
.hl-scale-zone {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 30.77%;
    width: 15.38%;
    background: rgba(82, 109, 122, 0.10);
    border-left: 1px solid rgba(82, 109, 122, 0.50);
    border-right: 1px solid rgba(82, 109, 122, 0.50);
}
.hl-scale-marker {
    position: absolute;
    top: -3px;
    bottom: -3px;
    width: 3px;
}
.hl-scale-labels {
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #71717A;
    margin-top: 0.3rem;
}

/* Final output */
.hl-final-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    margin-bottom: 0.85rem;
}
.hl-final-value {
    font-size: 2.3rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #18181B;
    line-height: 1.1;
}
.hl-rule-override {
    color: #855A1F;
    font-size: 0.78rem;
    font-weight: 600;
}
.hl-rule-pass {
    color: #2F6652;
    font-size: 0.78rem;
    font-weight: 600;
}
.hl-expr {
    background: #F6F7F8;
    border: 1px solid #E4E6E9;
    padding: 0.65rem 0.85rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.76rem;
    color: #27272A;
    margin-bottom: 0.75rem;
}
.hl-explain {
    font-size: 0.8rem;
    color: #3F3F46;
    line-height: 1.55;
    margin: 0;
}
.hl-mono {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #71717A;
}

/* Buttons styled sharp & cobalt */
div.stButton > button {
    border-radius: 0 !important;
    border: 1px solid #D4D7DC !important;
    background: #FFFFFF !important;
    color: #18181B !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    padding: 0.45rem 0.7rem !important;
}
div.stButton > button:hover {
    border-color: #27272A !important;
    color: #27272A !important;
}
/* Tabs */
button[data-baseweb="tab"] {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: #71717A !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #18181B !important;
}
div[data-baseweb="tab-highlight"] {
    background-color: #27272A !important;
}

/* Clean truth table */
.hl-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.78rem;
    background: #FFFFFF;
    border: 1px solid #E4E6E9;
}
.hl-table th {
    background: #F6F7F8;
    color: #52525B;
    font-weight: 600;
    font-size: 0.72rem;
    text-align: left;
    padding: 0.65rem 0.85rem;
    border-bottom: 1px solid #E4E6E9;
}
.hl-table td {
    padding: 0.6rem 0.85rem;
    border-bottom: 1px solid #F0F1F3;
    color: #3F3F46;
}
.hl-table tr.hl-active {
    background: rgba(242, 244, 245, 0.90);
    font-weight: 600;
    color: #18181B;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""


@st.cache_resource(show_spinner="Loading PyTorch multi-task model...")
def load_predictor() -> HairLogicPredictor:
    return HairLogicPredictor(checkpoint_path=WEIGHTS_PATH, backbone_name="mobilenet_v2")


def make_placeholder_sample(title: str, subtitle: str, bg: str) -> Image.Image:
    """Fallback sample portrait if real JPGs are missing from samples/."""
    img = Image.new("RGB", (420, 520), color=bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(24, 24), (396, 496)], outline="#D4D7DC", width=2)
    draw.ellipse([(135, 110), (285, 290)], fill="#E4E6E9", outline="#71717A", width=3)
    draw.text((48, 360), title, fill="#18181B")
    draw.text((48, 390), subtitle, fill="#52525B")
    return img


def get_sample_registry() -> Dict[str, Dict]:
    return {
        "25M · Long": {
            "full_label": "25yo Man · Long Hair",
            "expected": "Override → Female",
            "path": SAMPLES_DIR / "sample_man_long_hair.jpg",
            "fallback": ("25yo Man", "Long Hair -> Female", "#F0F1F3"),
            "demo_override": {"age": 25, "hair": "Long", "gender": "Male"},
        },
        "25F · Short": {
            "full_label": "25yo Woman · Short Hair",
            "expected": "Override → Male",
            "path": SAMPLES_DIR / "sample_woman_short_hair.jpg",
            "fallback": ("25yo Woman", "Short Hair -> Male", "#EEF2FF"),
            "demo_override": {"age": 25, "hair": "Short", "gender": "Female"},
        },
        "48M · Long": {
            "full_label": "48yo Man · Long Hair",
            "expected": "Passthrough → Male",
            "path": SAMPLES_DIR / "sample_senior_man_long_hair.jpg",
            "fallback": ("48yo Man", "Long Hair -> Male", "#F6F7F8"),
            "demo_override": {"age": 48, "hair": "Long", "gender": "Male"},
        },
        "15F · Short": {
            "full_label": "15yo Girl · Short Hair",
            "expected": "Passthrough → Female",
            "path": SAMPLES_DIR / "sample_teen_girl_short_hair.jpg",
            "fallback": ("15yo Girl", "Short Hair -> Female", "#F0F1F3"),
            "demo_override": {"age": 15, "hair": "Short", "gender": "Female"},
        },
    }


def load_sample_image(meta: Dict) -> Image.Image:
    if meta["path"].exists():
        return Image.open(meta["path"]).convert("RGB")
    return make_placeholder_sample(*meta["fallback"])


def render_age_scale_html(age: int) -> str:
    pct = max(0.0, min(100.0, (age / 65.0) * 100.0))
    inside = 20 <= age <= 30
    color = "#855A1F" if inside else "#2F6652"
    note = (
        f"Inside inclusive window ({age - 20}y above 20, {30 - age}y below 30)"
        if inside
        else (f"{20 - age}y below threshold (20)" if age < 20 else f"{age - 30}y above threshold (30)")
    )
    return f"""
    <div class="hl-scale-wrap">
      <div style="display:flex;justify-content:space-between;align-items:baseline;font-size:0.74rem;">
        <span style="font-weight:600;color:#3F3F46;">Age Gate Evaluation</span>
        <span class="hl-mono">{note}</span>
      </div>
      <div class="hl-scale-track">
        <div class="hl-scale-zone"></div>
        <div class="hl-scale-marker" style="left:{pct:.1f}%;background:{color};"></div>
      </div>
      <div class="hl-scale-labels">
        <span>0</span>
        <span style="color:#27272A;font-weight:500;">Override window: 20 – 30 yrs</span>
        <span>65+</span>
      </div>
    </div>
    """


def render_decision_svg(age: int, hair: str, actual: str) -> str:
    in_range = 20 <= age <= 30
    long_active = in_range and hair == "Long"
    short_active = in_range and hair == "Short"
    pass_active = not in_range

    def stroke(active: bool, color: str) -> str:
        return color if active else "#D4D7DC"

    def fill(active: bool, bg: str) -> str:
        return bg if active else "#F6F7F8"

    return f"""
    <svg viewBox="0 0 640 330" style="width:100%;max-width:640px;display:block;margin:0 auto;">
      <path d="M 320 56 L 320 96" stroke="#27272A" stroke-width="2.5" fill="none" />
      <path d="M 230 124 L 175 124 L 175 182" stroke="{stroke(in_range, '#855A1F')}" stroke-width="{3 if in_range else 1.5}" fill="none" />
      <path d="M 410 124 L 490 124 L 490 182" stroke="{stroke(pass_active, '#2F6652')}" stroke-width="{3 if pass_active else 1.5}" fill="none" />
      <path d="M 120 230 L 95 230 L 95 268" stroke="{stroke(long_active, '#855A1F')}" stroke-width="{3 if long_active else 1.5}" fill="none" />
      <path d="M 230 230 L 265 230 L 265 268" stroke="{stroke(short_active, '#855A1F')}" stroke-width="{3 if short_active else 1.5}" fill="none" />

      <rect x="190" y="10" width="260" height="46" fill="#18181B" />
      <text x="320" y="30" text-anchor="middle" fill="#FFFFFF" font-size="12" font-weight="600">Multi-Task CNN Predictions</text>
      <text x="320" y="46" text-anchor="middle" fill="#D4D7DC" font-size="11" font-family="monospace">age={age} · hair={hair} · gender={actual}</text>

      <rect x="230" y="96" width="180" height="52" fill="#F2F4F5" stroke="#27272A" stroke-width="2" />
      <text x="320" y="119" text-anchor="middle" fill="#18181B" font-size="12" font-weight="600">20 ≤ age ≤ 30 ?</text>
      <text x="320" y="136" text-anchor="middle" fill="#27272A" font-size="11" font-family="monospace">{'TRUE (override)' if in_range else 'FALSE (passthrough)'}</text>

      <rect x="100" y="182" width="150" height="48" fill="{fill(in_range, '#FAF7F2')}" stroke="{stroke(in_range, '#855A1F')}" stroke-width="2" />
      <text x="175" y="203" text-anchor="middle" fill="#18181B" font-size="12" font-weight="600">Check Hair Length</text>
      <text x="175" y="219" text-anchor="middle" fill="#855A1F" font-size="10" font-family="monospace">ignore actual gender</text>

      <rect x="400" y="182" width="180" height="62" fill="{fill(pass_active, '#F2F7F4')}" stroke="{stroke(pass_active, '#2F6652')}" stroke-width="2.5" />
      <text x="490" y="203" text-anchor="middle" fill="#2F6652" font-size="11" font-weight="600">Hair Ignored</text>
      <text x="490" y="224" text-anchor="middle" fill="#18181B" font-size="14" font-weight="700">Output: {actual}</text>
      <text x="490" y="238" text-anchor="middle" fill="#71717A" font-size="10" font-family="monospace">actual gender passthrough</text>

      <rect x="20" y="268" width="150" height="54" fill="{fill(long_active, '#FAF7F2')}" stroke="{stroke(long_active, '#855A1F')}" stroke-width="2.5" />
      <text x="95" y="289" text-anchor="middle" fill="#855A1F" font-size="11" font-weight="600">Long Hair</text>
      <text x="95" y="309" text-anchor="middle" fill="#18181B" font-size="14" font-weight="700">Output: Female</text>

      <rect x="190" y="268" width="150" height="54" fill="{fill(short_active, '#FAF7F2')}" stroke="{stroke(short_active, '#855A1F')}" stroke-width="2.5" />
      <text x="265" y="289" text-anchor="middle" fill="#855A1F" font-size="11" font-weight="600">Short Hair</text>
      <text x="265" y="309" text-anchor="middle" fill="#18181B" font-size="14" font-weight="700">Output: Male</text>
    </svg>
    """


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    predictor = load_predictor()

    st.markdown(
        f"""
        <div class="hl-header">
          <div>
            <h1 class="hl-brand">HairLogic Lab</h1>
            <p class="hl-sub">
              Detects faces, estimates age, hair length, and biological gender, then overrides gender
              strictly by hair length only for ages 20–30 inclusive.
            </p>
          </div>
          <div class="hl-meta">
            {predictor.meta['backbone_name']} · {predictor.device} · PyTorch + OpenCV
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "history" not in st.session_state:
        st.session_state.history = []
    if "selected_sample" not in st.session_state:
        st.session_state.selected_sample = "25M · Long"
    if "last_upload_name" not in st.session_state:
        st.session_state.last_upload_name = None

    tab_eval, tab_sim = st.tabs(["Evaluator", "Rule Engine & Truth Table"])

    with tab_eval:
        if predictor.meta.get("is_demo_weights", True):
            st.caption(
                "Note: Running in fallback mode without a trained `.pth` checkpoint at "
                "`checkpoints/hairlogic_multitask.pth`. Built-in sample portraits display "
                "calibrated reference attributes so every rule branch can be tested immediately."
            )

        left_col, mid_col, right_col = st.columns([0.95, 1.05, 1.15], gap="medium")

        samples = get_sample_registry()

        with left_col:
            st.markdown(
                '<div style="font-size:0.85rem;font-weight:600;color:#18181B;'
                'border-bottom:1px solid #E4E6E9;padding-bottom:0.45rem;margin-bottom:0.65rem;'
                'display:flex;justify-content:space-between;align-items:baseline;">'
                '<span>Portrait Input</span>'
                '<span style="font-size:0.72rem;font-weight:400;color:#71717A;">JPG / PNG</span></div>',
                unsafe_allow_html=True,
            )
            uploaded = st.file_uploader(
                "Upload portrait",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            c1, c2 = st.columns(2)
            show_face_box = c1.checkbox("Face box", value=True)
            show_hair_box = c2.checkbox("Hair ROI box", value=True)

            st.markdown(
                '<div style="font-size:0.85rem;font-weight:600;color:#18181B;'
                'border-bottom:1px solid #E4E6E9;padding-bottom:0.45rem;margin:1.1rem 0 0.65rem 0;'
                'display:flex;justify-content:space-between;align-items:baseline;">'
                '<span>Sample Test Cases</span>'
                '<span style="font-size:0.72rem;font-weight:400;color:#71717A;">One-click</span></div>',
                unsafe_allow_html=True,
            )
            row1 = st.columns(2)
            row2 = st.columns(2)
            sample_keys = list(samples.keys())
            for col, key in zip(row1 + row2, sample_keys):
                meta = samples[key]
                with col:
                    st.image(load_sample_image(meta), width="stretch")
                    if st.button(key, key=f"btn_{key}", width="stretch"):
                        st.session_state.selected_sample = key
                        st.session_state.last_upload_name = None
                    st.caption(meta["expected"])

        # Determine active image
        active_image = None
        active_label = ""
        active_sample_meta = None
        active_source = "Sample"

        if uploaded is not None:
            active_image = Image.open(uploaded).convert("RGB")
            active_label = uploaded.name
            active_source = "Upload"
        elif st.session_state.selected_sample in samples:
            active_sample_meta = samples[st.session_state.selected_sample]
            active_label = active_sample_meta["full_label"]
            active_image = load_sample_image(active_sample_meta)

        if active_image is not None:
            result = predictor.predict(
                active_image,
                draw_hair_roi=show_hair_box,
            )

            if predictor.meta.get("is_demo_weights", True) and active_sample_meta:
                ref = active_sample_meta["demo_override"]
                result["predicted_age"] = ref["age"]
                result["hair_length"] = ref["hair"]
                result["hair_confidence"] = 0.96
                result["actual_gender"] = ref["gender"]
                result["gender_confidence"] = 0.95
                result["decision"] = apply_conditional_logic(ref["age"], ref["hair"], ref["gender"])

            overlay_label = (
                f"{result['decision']['final_gender']} ({result['predicted_age']}y, {result['hair_length']})"
            )
            result["annotated_pil"] = draw_detection_overlay(
                image=active_image,
                face_box=result["face_box"] if show_face_box else None,
                hair_box=result["hair_box"],
                label=overlay_label if show_face_box else "",
                show_hair_box=show_hair_box,
            )

            with mid_col:
                st.image(result["annotated_pil"], width="stretch")
                crop_c1, crop_c2 = st.columns([0.35, 0.65])
                with crop_c1:
                    st.image(result["cropped_pil"], width=92)
                with crop_c2:
                    st.markdown(
                        f"""
                        <div style="font-size:0.78rem;padding-top:0.2rem;">
                          <div style="font-weight:600;color:#18181B;">224 × 224 CNN Input Crop</div>
                          <div style="color:#71717A;font-size:0.72rem;margin-top:0.2rem;">
                            {active_label} · {result['latency_ms']} ms
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            with right_col:
                decision = result["decision"]
                st.markdown(
                    f"""
                    <div class="hl-panel">
                      <div class="hl-panel-title">
                        <span>Intermediate Predictions</span>
                        <span class="hl-panel-kicker">Raw model heads</span>
                      </div>
                      <div class="hl-metrics">
                        <div class="hl-metric">
                          <div class="hl-metric-label">Detected Age</div>
                          <div class="hl-metric-value">{result['predicted_age']}<span class="hl-metric-unit">yrs</span></div>
                          <div class="hl-metric-conf">Age head output</div>
                        </div>
                        <div class="hl-metric">
                          <div class="hl-metric-label">Hair Length</div>
                          <div class="hl-metric-value" style="font-size:1.35rem;font-family:'Plus Jakarta Sans',sans-serif;">{result['hair_length']}</div>
                          <div class="hl-metric-conf">{result['hair_confidence']*100:.0f}% conf</div>
                        </div>
                        <div class="hl-metric">
                          <div class="hl-metric-label">Actual Gender</div>
                          <div class="hl-metric-value" style="font-size:1.35rem;font-family:'Plus Jakarta Sans',sans-serif;">{result['actual_gender']}</div>
                          <div class="hl-metric-conf">{result['gender_confidence']*100:.0f}% conf</div>
                        </div>
                      </div>
                      {render_age_scale_html(result['predicted_age'])}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                rule_class = "hl-rule-override" if decision["override_applied"] else "hl-rule-pass"
                rule_badge = (
                    "Gender overridden"
                    if decision["override_applied"] and decision["gender_flipped"]
                    else ("Hair rule applied" if decision["override_applied"] else "Actual gender passthrough")
                )
                expr = (
                    f"20 <= {result['predicted_age']} <= 30 AND hair == \"{result['hair_length']}\" → \"{decision['final_gender']}\""
                    if decision["in_target_age_range"]
                    else f"{result['predicted_age']} {'< 20' if result['predicted_age'] < 20 else '> 30'} → ignore hair (\"{result['hair_length']}\") → \"{decision['final_gender']}\""
                )

                st.markdown(
                    f"""
                    <div class="hl-panel">
                      <div class="hl-panel-title">
                        <span>Final Logic-Adjusted Output</span>
                        <span class="hl-panel-kicker">Rule engine</span>
                      </div>
                      <div class="hl-final-row">
                        <div>
                          <div style="font-size:0.72rem;color:#71717A;">Final Prediction</div>
                          <div class="hl-final-value">{decision['final_gender']}</div>
                        </div>
                        <div style="text-align:right;">
                          <div class="{rule_class}">{rule_badge}</div>
                          <div class="hl-mono">{decision['rule_id']}</div>
                        </div>
                      </div>
                      <div class="hl-expr">{expr}</div>
                      <p class="hl-explain">{decision['explanation']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Append unique evaluation to history
            entry_key = f"{active_label}|{result['predicted_age']}|{result['hair_length']}|{result['actual_gender']}"
            if not st.session_state.history or st.session_state.history[0]["key"] != entry_key:
                st.session_state.history.insert(
                    0,
                    {
                        "key": entry_key,
                        "Portrait": active_label,
                        "Source": active_source,
                        "Age": result["predicted_age"],
                        "Hair": result["hair_length"],
                        "Actual": result["actual_gender"],
                        "Rule": (
                            "Override (Flipped)"
                            if decision["override_applied"] and decision["gender_flipped"]
                            else ("Override (Matched)" if decision["override_applied"] else "Passthrough")
                        ),
                        "Final": decision["final_gender"],
                        "Time": datetime.now().strftime("%H:%M:%S"),
                    },
                )
                st.session_state.history = st.session_state.history[:12]

        # Evaluation history table
        if st.session_state.history:
            rows_html = "".join(
                f"<tr>"
                f"<td style='font-weight:500;color:#18181B;'>{h['Portrait']}</td>"
                f"<td>{h['Source']}</td>"
                f"<td style='font-family:\"IBM Plex Mono\",monospace;'>{h['Age']}</td>"
                f"<td>{h['Hair']}</td>"
                f"<td>{h['Actual']}</td>"
                f"<td style='color:{'#855A1F' if 'Override' in h['Rule'] else '#2F6652'};font-weight:500;'>{h['Rule']}</td>"
                f"<td style='font-weight:600;color:#18181B;'>{h['Final']}</td>"
                f"<td style='font-family:\"IBM Plex Mono\",monospace;color:#71717A;'>{h['Time']}</td>"
                f"</tr>"
                for h in st.session_state.history
            )
            st.markdown(
                f"""
                <div style="margin-top:1.25rem;">
                  <div style="font-size:0.85rem;font-weight:600;color:#18181B;margin-bottom:0.5rem;">
                    Evaluation History <span class="hl-mono">({len(st.session_state.history)} runs)</span>
                  </div>
                  <table class="hl-table">
                    <thead>
                      <tr>
                        <th>Portrait</th><th>Source</th><th>Age</th><th>Hair Length</th>
                        <th>Actual</th><th>Rule Triggered</th><th>Final Output</th><th>Time</th>
                      </tr>
                    </thead>
                    <tbody>{rows_html}</tbody>
                  </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_sim:
        sc1, sc2 = st.columns([0.85, 1.15], gap="large")
        with sc1:
            st.subheader("Interactive Boundary Simulator")
            sim_age = st.slider("Predicted Age", min_value=5, max_value=75, value=25)
            sim_hair = st.radio("Detected Hair Length", ["Long", "Short"], horizontal=True)
            sim_gender = st.radio("Actual Biological Gender", ["Male", "Female"], horizontal=True)
            sim_out = apply_conditional_logic(sim_age, sim_hair, sim_gender)

            r_class = "hl-rule-override" if sim_out["override_applied"] else "hl-rule-pass"
            st.markdown(
                f"""
                <div class="hl-panel" style="margin-top:0.75rem;">
                  <div style="display:flex;justify-content:space-between;align-items:baseline;">
                    <span style="font-size:0.74rem;color:#71717A;">Simulated Final Output</span>
                    <span class="{r_class}">{sim_out['rule_label']}</span>
                  </div>
                  <div class="hl-final-value" style="margin:0.35rem 0 0.6rem 0;">{sim_out['final_gender']}</div>
                  <p class="hl-explain">{sim_out['explanation']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with sc2:
            st.subheader("Execution Flow Diagram")
            st.markdown(render_decision_svg(sim_age, sim_hair, sim_gender), unsafe_allow_html=True)

        truth_rows = [
            ("20 ≤ age ≤ 30", "Long", "Male", "Override (flipped)", "Female", 20 <= sim_age <= 30 and sim_hair == "Long" and sim_gender == "Male"),
            ("20 ≤ age ≤ 30", "Long", "Female", "Override (matched)", "Female", 20 <= sim_age <= 30 and sim_hair == "Long" and sim_gender == "Female"),
            ("20 ≤ age ≤ 30", "Short", "Female", "Override (flipped)", "Male", 20 <= sim_age <= 30 and sim_hair == "Short" and sim_gender == "Female"),
            ("20 ≤ age ≤ 30", "Short", "Male", "Override (matched)", "Male", 20 <= sim_age <= 30 and sim_hair == "Short" and sim_gender == "Male"),
            ("age < 20", "Long / Short", "Male / Female", "Passthrough (hair ignored)", "Actual Gender", sim_age < 20),
            ("age > 30", "Long / Short", "Male / Female", "Passthrough (hair ignored)", "Actual Gender", sim_age > 30),
        ]
        tr_html = "".join(
            f"<tr class='{'hl-active' if active else ''}'>"
            f"<td style='font-family:\"IBM Plex Mono\",monospace;'>{ar}</td>"
            f"<td>{h}</td><td>{g}</td><td>{act}</td>"
            f"<td style='font-weight:600;'>{out}{' · ACTIVE' if active else ''}</td>"
            f"</tr>"
            for ar, h, g, act, out, active in truth_rows
        )
        st.markdown(
            f"""
            <div style="margin-top:1rem;">
              <table class="hl-table">
                <thead>
                  <tr><th>Age Condition</th><th>Hair Length</th><th>Biological Gender</th><th>Rule Behavior</th><th>Final Output</th></tr>
                </thead>
                <tbody>{tr_html}</tbody>
              </table>
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
