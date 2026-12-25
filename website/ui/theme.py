"""Design tokens and global CSS for the Streamlit app.

Native Streamlit widgets get their colours from .streamlit/config.toml ([theme.light] and
[theme.dark]). The custom HTML pieces below use the same tokens through CSS variables, so both
follow the active theme.
"""
import streamlit as st

LIGHT = {
    "bg": "#F8FAFC", "surface": "#FFFFFF", "text": "#0F172A", "muted": "#475569", "subtle": "#64748B",
    "accent": "#4F46E5", "accent_soft": "#EEF2FF", "border": "#E2E8F0", "grid": "#EEF2F7",
    "success": "#047857", "success_soft": "#ECFDF5", "error": "#DC2626", "error_soft": "#FEF2F2",
    "warn": "#B45309", "warn_soft": "#FFFBEB",
    # chart series (validated for colour-blind separation on the light surface)
    "standard": "#D97706", "robust": "#6366F1",
}
DARK = {
    "bg": "#0B1120", "surface": "#111827", "text": "#F1F5F9", "muted": "#CBD5E1", "subtle": "#94A3B8",
    "accent": "#818CF8", "accent_soft": "#1E1B4B", "border": "#263244", "grid": "#1F2937",
    "success": "#34D399", "success_soft": "#052E2B", "error": "#F87171", "error_soft": "#3B0D0D",
    "warn": "#FBBF24", "warn_soft": "#332200",
    # chart series (validated on the dark surface #111827)
    "standard": "#D97706", "robust": "#6366F1",
}


# Custom HTML/SVG uses CSS variables. Each one is light-dark(light, dark), so it follows the theme the
# visitor picks (device setting, or the app menu > Light / Dark) immediately, without a rerun.
_KEYS = list(LIGHT)
HTML = {k: f"var(--{k.replace('_', '-')})" for k in _KEYS}

# Charts (Vega) and the compare slider (an iframe) can't read the page's CSS variables, so they use
# colours that read well on both the light and the dark surface. Series pair validated on #FFFFFF and #111827.
CHART = {
    "text": "#7B8494", "muted": "#7B8494", "subtle": "#7B8494",
    "grid": "rgba(148,163,184,0.22)", "border": "rgba(148,163,184,0.45)",
    "standard": "#D97706", "robust": "#6366F1", "accent": "#6366F1",
}


def palette():
    """Tokens for custom HTML (CSS variables that follow the active theme)."""
    return HTML


def chart_palette():
    return CHART


def inject_css(t=None):
    vars = "\n".join(f"  --{k.replace('_', '-')}:light-dark({LIGHT[k]}, {DARK[k]});" for k in _KEYS)
    st.markdown(f"""
<style>
:root {{
{vars}
  --radius:12px; --shadow:0 1px 2px rgba(15,23,42,.05), 0 1px 3px rgba(15,23,42,.04);
}}
/* Streamlit chrome: keep only the small menu (it holds Settings > light/dark theme); the app has its own nav bar */
header[data-testid="stHeader"] {{ background:transparent; height:2.6rem; pointer-events:none; }}
header[data-testid="stHeader"] [data-testid="stToolbar"] {{ pointer-events:none; }}
[data-testid="stMainMenu"], [data-testid="stStatusWidget"] {{ pointer-events:auto; }}
[data-testid="stDecoration"], .stAppDeployButton, footer {{ display:none !important; }}
.block-container {{ padding-top:1rem; padding-bottom:3rem; max-width:1280px; }}
h1, h2, h3, h4 {{ letter-spacing:-.01em; }}
[data-testid="stHeaderActionElements"] {{ display:none !important; }}

/* nav bar */
.nav {{ display:flex; align-items:center; gap:10px; height:44px; }}
.nav .brand {{ font-weight:650; font-size:15px; color:var(--text); letter-spacing:-.01em; white-space:nowrap; }}
.nav .brand small {{ color:var(--subtle); font-weight:500; margin-left:6px; font-size:12px; }}
.nav svg {{ flex:none; }}

/* page heading */
.page-head h1 {{ font-size:1.6rem; font-weight:700; margin:0; padding:0; color:var(--text); }}
.page-head p {{ color:var(--muted); margin:.25rem 0 0; font-size:.98rem; }}
.hr {{ height:1px; background:var(--border); margin:.6rem 0 1rem; }}

/* small building blocks */
.eyebrow {{ font-size:12px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--subtle); margin:0 0 6px; }}
.meta {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }}
.tag {{ display:inline-flex; align-items:center; gap:6px; font-size:12.5px; padding:3px 9px; border-radius:999px;
        border:1px solid var(--border); color:var(--muted); background:var(--surface); white-space:nowrap; }}
.tag b {{ color:var(--text); font-weight:600; }}
.chip {{ display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:600; padding:3px 10px; border-radius:999px; white-space:nowrap; }}
.chip svg {{ width:14px; height:14px; }}
.chip.ok {{ color:var(--success); background:var(--success-soft); }}
.chip.bad {{ color:var(--error); background:var(--error-soft); }}
.chip.info {{ color:var(--accent); background:var(--accent-soft); }}
.chip.warn {{ color:var(--warn); background:var(--warn-soft); }}
.summary {{ border-left:3px solid var(--accent); background:var(--accent-soft); color:var(--text); border-radius:8px;
            padding:12px 16px; font-size:.98rem; line-height:1.55; }}
.mcard {{ border:1px solid var(--border); background:var(--surface); border-radius:var(--radius); padding:14px 16px;
          box-shadow:var(--shadow); height:100%; transition:border-color .2s ease, box-shadow .2s ease; }}
.mcard:hover {{ border-color:color-mix(in srgb, var(--accent) 35%, var(--border)); }}
.mcard .top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; }}
.mcard h4 {{ margin:0; padding:0; font-size:.98rem; color:var(--text); display:flex; align-items:center; gap:8px; }}
.swatch {{ width:10px; height:10px; border-radius:3px; display:inline-block; }}
.flow {{ display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-top:12px; font-size:14px; color:var(--text); }}
.flow .p {{ border:1px solid var(--border); border-radius:8px; padding:4px 10px; }}
.flow .p span {{ color:var(--subtle); margin-left:4px; }}
.flow .arr {{ color:var(--subtle); }}
.note {{ color:var(--subtle); font-size:13px; margin-top:8px; }}
.kpis {{ display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:12px; }}
.kpi {{ border:1px solid var(--border); background:var(--surface); border-radius:var(--radius); padding:14px 16px; box-shadow:var(--shadow); }}
.kpi .v {{ font-size:1.45rem; font-weight:700; color:var(--text); letter-spacing:-.02em; }}
.kpi .l {{ font-size:13px; color:var(--muted); margin-top:2px; }}
.kpi .v small {{ font-size:.85rem; color:var(--subtle); font-weight:500; }}
.badge-fixed {{ display:inline-block; font-size:11.5px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
                color:var(--subtle); border:1px dashed var(--border); padding:2px 8px; border-radius:6px; }}
.thumbs {{ display:flex; gap:8px; flex-wrap:wrap; margin:2px 0 6px; }}
.thumbs > div {{ margin:0; width:calc(20% - 7px); min-width:56px; text-align:center; }}
.thumbs img {{ width:100%; height:auto; max-width:none; object-fit:cover; aspect-ratio:1; image-rendering:pixelated; border-radius:8px; border:2px solid transparent;
  transition:border-color .15s ease; }}
.thumbs .on img {{ border-color:var(--accent); }}
.thumbs .cap {{ display:block; font-size:11.5px; color:var(--muted); margin-top:3px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.thumbs .on .cap {{ color:var(--accent); font-weight:600; }}
.badge-live {{ display:inline-block; font-size:11.5px; font-weight:600; letter-spacing:.04em; text-transform:uppercase;
               color:var(--accent); background:var(--accent-soft); padding:2px 8px; border-radius:6px; }}
.diagram {{ width:100%; overflow-x:auto; }}
.diagram svg {{ max-width:100%; height:auto; }}

/* interactions: short, subtle, and off for people who prefer reduced motion */
.stButton button, .stDownloadButton button {{ transition:transform .15s ease, box-shadow .15s ease, background-color .15s ease; }}
.stButton button:hover, .stDownloadButton button:hover {{ transform:translateY(-1px); }}
[data-testid="stImage"] img {{ animation:fadein .25s ease both; border-radius:8px; }}
[data-testid="stVegaLiteChart"] {{ animation:fadein .25s ease both; }}
@keyframes fadein {{ from {{ opacity:0; }} to {{ opacity:1; }} }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ animation:none !important; transition:none !important; }} }}

/* small screens */
@media (max-width: 900px) {{ .kpis {{ grid-template-columns:repeat(2, minmax(0,1fr)); }} }}
@media (max-width: 640px) {{
  .block-container {{ padding-left:1rem; padding-right:1rem; }}
  .page-head h1 {{ font-size:1.35rem; }}
  .nav .brand small {{ display:none; }}
}}
</style>
""", unsafe_allow_html=True)
