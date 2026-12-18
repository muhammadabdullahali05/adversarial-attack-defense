"""Builds the downloadable PDF report with ReportLab."""
import io
from datetime import datetime, timezone

from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
LINE = colors.HexColor("#e2e8f0")
NORMAL = colors.HexColor("#e11d48")
ROBUST = colors.HexColor("#2563eb")


def _img(pil, w):
    buf = io.BytesIO()
    pil.save(buf, "PNG")
    buf.seek(0)
    return Image(buf, width=w, height=w)


def _chart(sw):
    d = Drawing(170 * mm, 70 * mm)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 14 * mm, 12 * mm, 150 * mm, 52 * mm
    lp.data = [list(zip(sw["eps"], [c * 100 for c in sw[k]["conf"]])) for k in ("normal", "robust")]
    for i, c in enumerate((NORMAL, ROBUST)):
        lp.lines[i].strokeColor = c
        lp.lines[i].strokeWidth = 2
        lp.lines[i].symbol = makeMarker("Circle", size=4, fillColor=c, strokeColor=c)
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax = 0, max(sw["eps"])
    lp.xValueAxis.valueSteps = sw["eps"]
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax, lp.yValueAxis.valueStep = 0, 100, 20
    for ax in (lp.xValueAxis, lp.yValueAxis):
        ax.labels.fontSize, ax.labels.fillColor, ax.strokeColor = 8, MUTED, LINE
    lp.yValueAxis.gridStrokeColor = LINE
    lp.yValueAxis.visibleGrid = True
    d.add(lp)
    d.add(String(14 * mm, 2 * mm, "Attack strength ε (×1/255)", fontSize=8, fillColor=MUTED))
    d.add(String(110 * mm, 2 * mm, "— Normal", fontSize=8, fillColor=NORMAL))
    d.add(String(132 * mm, 2 * mm, "— Robust", fontSize=8, fillColor=ROBUST))
    return d


def build_pdf(res, sw, filename="image"):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Adversarial robustness report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], alignment=0, fontSize=20, textColor=INK, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=13, textColor=INK, spaceBefore=10, spaceAfter=6)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13, textColor=INK)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=MUTED)
    n, r = res["models"]["normal"], res["models"]["robust"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    s = [Paragraph("Adversarial Robustness Report", h1),
         Paragraph(f"Generated {now} · Image: {filename}", small), Spacer(1, 8)]

    # summary
    def verdict(m):
        return "<font color='#e11d48'>fooled</font>" if m["flipped"] else "<font color='#16a34a'>held</font>"
    if res["eps"] == 0:
        s.append(Paragraph(
            f"No attack was added: the image was tested as uploaded. The normal model says "
            f"<b>{n['clean_label']}</b> ({n['clean_conf']:.0%}) and the robust model says "
            f"<b>{r['clean_label']}</b> ({r['clean_conf']:.0%}). If the image was attacked elsewhere, "
            f"a disagreement between the two suggests the normal model was fooled.", body))
    else:
        s.append(Paragraph(
            f"A <b>{res['attack_name']}</b> attack with strength <b>ε = {res['eps']}/255</b> "
            f"(defense: {res['defense_name']}) was run against each model. "
            f"The normal model was {verdict(n)} and the robust model {verdict(r)}.", body))

    s.append(Paragraph("Images", h2))
    I = res["images"]
    w = 38 * mm
    t = Table([[_img(I["original"], w), _img(I["normal_noise"], w), _img(I["normal_adv"], w), _img(I["robust_adv"], w)],
               ["Original (32×32)", "Noise added (×10)", "Attacked: normal", "Attacked: robust"]],
              colWidths=[w + 3 * mm] * 4)
    t.setStyle(TableStyle([("FONTSIZE", (0, 1), (-1, 1), 8), ("TEXTCOLOR", (0, 1), (-1, 1), MUTED),
                           ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    s.append(t)

    s.append(Paragraph("Predictions", h2))
    rows = [["Model", "Before attack", "After attack", "Confidence drop", "Result"]]
    for label, m in [("Normal", n), ("Robust", r)]:
        rows.append([label, f"{m['clean_label']} ({m['clean_conf']:.0%})",
                     f"{m['attacked_label']} ({m['attacked_conf']:.0%})",
                     f"{m['conf_drop']:.0%}", "Fooled" if m["flipped"] else "Held"])
    t = Table(rows, colWidths=[28 * mm, 40 * mm, 40 * mm, 30 * mm, 24 * mm])
    t.setStyle(TableStyle([
        ("FONTSIZE", (0, 0), (-1, -1), 9), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, 0), MUTED), ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("TEXTCOLOR", (4, 1), (4, 1), NORMAL if n["flipped"] else colors.HexColor("#16a34a")),
        ("TEXTCOLOR", (4, 2), (4, 2), NORMAL if r["flipped"] else colors.HexColor("#16a34a")),
    ]))
    s.append(t)

    s.append(Paragraph("Confidence vs attack strength", h2))
    s.append(Paragraph("How sure each model stays about its original answer as ε grows.", small))
    s.append(_chart(sw))

    cam_head = Paragraph("Where the models look (Grad-CAM)", h2)
    w = 38 * mm
    t = Table([[_img(I["normal_cam_clean"], w), _img(I["normal_cam_adv"], w), _img(I["robust_cam_clean"], w), _img(I["robust_cam_adv"], w)],
               ["Normal, before", "Normal, after", "Robust, before", "Robust, after"]],
              colWidths=[w + 3 * mm] * 4)
    t.setStyle(TableStyle([("FONTSIZE", (0, 1), (-1, 1), 8), ("TEXTCOLOR", (0, 1), (-1, 1), MUTED),
                           ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    s.append(KeepTogether([cam_head, t]))

    s.append(Spacer(1, 10))
    s.append(Paragraph(
        "Models: ResNet-18 trained on CIFAR-10 (32×32 images, 10 classes). The robust model was "
        "adversarially trained on clean + FGSM (ε = 8/255) images. Each attack is built against the "
        "model it is tested on (white-box). Uploaded images are resized to 32×32.", small))
    doc.build(s)
    return buf.getvalue()
