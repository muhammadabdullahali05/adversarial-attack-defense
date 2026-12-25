"""Small reusable HTML pieces (logo, icons, status chips, cards, diagrams, image comparison)."""
import base64
import html
import io

import streamlit.components.v1 as components

# Lucide-style stroke icons (24x24 viewBox)
_ICON_PATHS = {
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "x": '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    "shuffle": '<path d="M2 18h1.4c1.3 0 2.5-.6 3.3-1.7l6.1-8.6c.7-1.1 2-1.7 3.3-1.7H22"/><path d="m18 2 4 4-4 4"/><path d="M2 6h1.9c1.5 0 2.9.9 3.6 2.2"/><path d="M22 18h-5.9c-1.3 0-2.6-.7-3.3-1.8l-.5-.8"/><path d="m18 14 4 4-4 4"/>',
    "equal": '<path d="M5 9h14"/><path d="M5 15h14"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "github": '<path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.403 5.403 0 0 0 4 9c0 3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/>',
}


def icon(name, size=14):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            f'{_ICON_PATHS[name]}</svg>')


def logo(accent, size=26):
    """Minimal pixel-grid mark: a 3x3 grid with one shifted 'perturbed' pixel."""
    cells = []
    for r in range(3):
        for c in range(3):
            x, y = 2 + c * 8, 2 + r * 8
            if (r, c) == (1, 2):
                cells.append(f'<rect x="{x + 1.5}" y="{y - 1.5}" width="6" height="6" rx="1.5" style="fill:{accent}"/>')
            else:
                op = 0.9 if (r + c) % 2 == 0 else 0.35
                cells.append(f'<rect x="{x}" y="{y}" width="6" height="6" rx="1.5" fill="currentColor" opacity="{op}"/>')
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 26 26" role="img" aria-label="Adversarial ML Lab logo">'
            f'{"".join(cells)}</svg>')


def esc(s):
    return html.escape(str(s))


def chip(text, kind="info", icon_name=None):
    ic = icon(icon_name) if icon_name else ""
    return f'<span class="chip {kind}">{ic}{esc(text)}</span>'


def tag(label, value):
    return f'<span class="tag">{esc(label)} <b>{esc(value)}</b></span>'


def pct(v):
    return f"{v * 100:.1f}%"


def model_card(name, color, m, test, true_label=None):
    """Prediction card for one model. Correct/incorrect is only claimed when the true label is known."""
    if test:
        status = chip("Prediction", "info", "info")
        flow = f'<span class="p">{esc(m["clean_label"])}<span>{pct(m["clean_conf"])}</span></span>'
    else:
        status = (chip("Prediction changed", "bad", "shuffle") if m["flipped"]
                  else chip("Prediction unchanged", "ok", "equal"))
        flow = (f'<span class="p">{esc(m["clean_label"])}<span>{pct(m["clean_conf"])}</span></span>'
                f'<span class="arr">→</span>'
                f'<span class="p">{esc(m["attacked_label"])}<span>{pct(m["attacked_conf"])}</span></span>')
    truth = ""
    if true_label:
        final = m["clean_label"] if test else m["attacked_label"]
        ok = final == true_label
        truth = " " + (chip(f"Correct ({true_label})", "ok", "check") if ok else chip(f"Wrong, true class is {true_label}", "bad", "x"))
    drop = ""
    if not test:
        drop = (f'<div class="note">Confidence in its first answer: {pct(m["clean_conf"])} → '
                f'{pct(max(m["clean_conf"] - m["conf_drop"], 0))}</div>')
    return (f'<div class="mcard"><div class="top"><h4><span class="swatch" style="background:{color}"></span>{esc(name)}</h4>'
            f'<div>{status}{truth}</div></div><div class="flow">{flow}</div>{drop}</div>')


def pil_to_data_uri(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def compare_slider(before, after, t, label_before="Original", label_after="Adversarial", height=380):
    """Before/after image comparison with a draggable divider (keyboard accessible range input)."""
    a, b = pil_to_data_uri(before), pil_to_data_uri(after)
    components.html(f"""
<!doctype html><html><head><style>
  body {{ margin:0; font-family:Inter,system-ui,sans-serif; background:transparent; }}
  .w {{ position:relative; width:min(100%, 300px); aspect-ratio:1/1; margin:0 auto; border-radius:10px; overflow:hidden;
        border:1px solid {t['border']}; user-select:none; }}
  .w img {{ position:absolute; inset:0; width:100%; height:100%; image-rendering:pixelated; }}
  .top {{ clip-path: inset(0 0 0 50%); }}
  .bar {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#fff; box-shadow:0 0 0 1px rgba(0,0,0,.25); pointer-events:none; }}
  .lab {{ position:absolute; top:8px; font-size:11px; font-weight:600; padding:2px 7px; border-radius:6px; background:rgba(15,23,42,.7); color:#fff; }}
  .l {{ left:8px; }} .r {{ right:8px; }}
  input {{ display:block; width:min(100%, 300px); margin:10px auto 0; accent-color:{t['accent']}; }}
  p {{ text-align:center; color:{t['subtle']}; font-size:12px; margin:6px 0 0; }}
</style></head><body>
  <div class="w" id="w"><img src="{a}" alt="{esc(label_before)}"><img class="top" id="top" src="{b}" alt="{esc(label_after)}">
    <div class="bar" id="bar"></div><span class="lab l">{esc(label_before)}</span><span class="lab r">{esc(label_after)}</span></div>
  <input type="range" min="0" max="100" value="50" id="s" aria-label="Move the divider between the two images">
  <p>Drag the slider to compare</p>
<script>
  const s=document.getElementById('s'), tp=document.getElementById('top'), bar=document.getElementById('bar');
  s.addEventListener('input', () => {{ tp.style.clipPath='inset(0 0 0 '+s.value+'%)'; bar.style.left=s.value+'%'; }});
</script></body></html>""", height=height)


def pipeline_diagram(t):
    """Image → + tiny perturbation → classifier → different answer."""
    box = lambda x, w, title, sub, fill="none", stroke=None: (  # noqa: E731
        f'<rect x="{x}" y="20" width="{w}" height="64" rx="10" style="fill:{fill};stroke:{stroke or t["border"]}"/>'
        f'<text x="{x + w / 2}" y="47" text-anchor="middle" font-size="13" font-weight="600" style="fill:{t["text"]}">{title}</text>'
        f'<text x="{x + w / 2}" y="66" text-anchor="middle" font-size="11.5" style="fill:{t["subtle"]}">{sub}</text>')
    arrow = lambda x1, x2: (f'<line x1="{x1}" y1="52" x2="{x2 - 6}" y2="52" style="stroke:{t["subtle"]}" stroke-width="1.5"/>'  # noqa: E731
                            f'<path d="M{x2 - 7},47 L{x2},52 L{x2 - 7},57" style="fill:none;stroke:{t["subtle"]}" stroke-width="1.5"/>')
    svg = ('<svg viewBox="0 0 760 104" role="img" aria-label="Attack pipeline diagram" font-family="Inter, sans-serif">'
           + box(0, 130, "Clean image x", "e.g. a cat, 32×32")
           + arrow(130, 170)
           + box(170, 150, "+ perturbation δ", "each pixel ≤ ε", t["accent_soft"], t["accent"])
           + arrow(320, 360)
           + box(360, 130, "x + δ", "looks the same")
           + arrow(490, 530)
           + box(530, 110, "Classifier", "ResNet-18")
           + arrow(640, 660)
           + f'<text x="664" y="48" font-size="13" font-weight="600" style="fill:{t["error"]}">"truck"</text>'
           + f'<text x="664" y="66" font-size="11.5" style="fill:{t["subtle"]}">wrong answer</text></svg>')
    return f'<div class="diagram">{svg}</div>'


def resnet_diagram(t):
    blocks = [("Input", "3×32×32"), ("Conv 3×3", "64"), ("Stage 1", "2 blocks · 64"), ("Stage 2", "2 blocks · 128"),
              ("Stage 3", "2 blocks · 256"), ("Stage 4", "2 blocks · 512"), ("Avg pool", "512"), ("Linear", "10 classes")]
    w, gap = 84, 10
    parts = []
    for i, (a, b) in enumerate(blocks):
        x = i * (w + gap)
        hl = i in (2, 3, 4, 5)
        parts.append(f'<rect x="{x}" y="10" width="{w}" height="58" rx="9" style="fill:{t["accent_soft"] if hl else "none"};'
                     f'stroke:{t["accent"] if hl else t["border"]}"/>'
                     f'<text x="{x + w / 2}" y="35" text-anchor="middle" font-size="12" font-weight="600" style="fill:{t["text"]}">{a}</text>'
                     f'<text x="{x + w / 2}" y="53" text-anchor="middle" font-size="10.5" style="fill:{t["subtle"]}">{b}</text>')
        if i < len(blocks) - 1:
            parts.append(f'<line x1="{x + w}" y1="39" x2="{x + w + gap}" y2="39" style="stroke:{t["subtle"]}"/>')
    total = len(blocks) * (w + gap) - gap
    return (f'<div class="diagram"><svg viewBox="0 0 {total} 78" role="img" aria-label="ResNet-18 architecture" '
            f'font-family="Inter, sans-serif">{"".join(parts)}</svg></div>')
