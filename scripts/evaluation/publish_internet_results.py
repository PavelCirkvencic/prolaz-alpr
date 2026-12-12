"""Produce an offline gallery, contact sheets and auditable per-image table from saved predictions."""

import csv
import html
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "datasets/internet_eval_2026-12-12"
OUT = ROOT / "reports/internet_eval_2026-12-12"
RUN = OUT / "final_image_e2e"
rows = json.loads((DS / "sources.json").read_text())
preds = {
    r["sample_id"]: r for r in map(json.loads, (RUN / "predictions.jsonl").read_text().splitlines())
}
metrics = json.loads((RUN / "metrics.json").read_text())
labels = {
    "good_light": "Dobro osvjetljenje",
    "shadow": "Sjena",
    "backlit_shadow": "Pozadinsko svjetlo / sjena",
    "distance": "Udaljena tablica",
    "overcast": "Oblačno",
    "wet_surface": "Mokra podloga",
    "grayscale": "Crno-bijela izvorna snimka",
    "perspective": "Kosa perspektiva",
    "sun_reflections": "Sunčeve refleksije",
    "low_light": "Slabo osvjetljenje",
    "frost": "Mraz na vozilu",
    "nearby_obstruction": "Predmet blizu tablice",
    "sun_glare": "Odbljesak sunca",
    "night": "Noć",
    "dusk": "Sumrak",
    "artificial_light": "Umjetno osvjetljenje",
    "vehicle_occlusion": "Zaklonjen dio vozila",
    "partial_occlusion": "Tablica prekrivena snijegom",
    "snow": "Snijeg u vožnji",
    "rain": "Kiša / prskanje",
    "fog": "Magla",
}
try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 19)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    big = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 30)
except OSError:
    font = small = big = ImageFont.load_default()


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return it / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - it) if it else 0.0


def plain(value):
    return html.unescape(re.sub("<[^>]+>", "", value or ""))


def esc(value):
    return html.escape(str(value))


(OUT / "overlays").mkdir(exist_ok=True)
(OUT / "plate_crops").mkdir(exist_ok=True)
results = []
cards = []
for row in rows:
    rec = preds[row["id"]]
    ps = rec["predictions"]
    best = max(ps, key=lambda p: iou(p["bbox_xyxy"], row["bbox_xyxy"]), default=None)
    overlap = iou(best["bbox_xyxy"], row["bbox_xyxy"]) if best else 0
    matched = best is not None and overlap >= 0.5
    key = best["normalized_key"] if best else None
    exact = bool(row["readable"] and matched and key == row["text_key"])
    accepted = bool(matched and best["accepted"])
    success = bool(exact and accepted)
    verdict = (
        "Nesigurna referentna oznaka"
        if not row["readable"]
        else "Točno"
        if success
        else "Tablica nije detektirana"
        if not matched
        else "Odustajanje"
        if not accepted
        else "Pogrešno prihvaćeno"
    )
    colour = (
        "#64748b"
        if not row["readable"]
        else "#1abf91"
        if success
        else "#ffba49"
        if not accepted
        else "#ff798b"
    )
    result = {
        "id": row["id"],
        "uvjet": labels[row["primary_condition"]],
        "referentna_oznaka": row["text_key"] or "",
        "referenca_jednoznacna": row["readable"],
        "ocr": key or "",
        "detektirano_iou_05": matched,
        "iou": round(overlap, 4),
        "prihvaceno": accepted,
        "tocno_ocitano": exact,
        "e2e_tocno_prihvaceno": success,
        "ishod": verdict,
        "ocr_score": best["ocr_score"] if best else None,
        "vrijeme_ms": rec["total_ms"],
        "broj_svih_detekcija": len(ps),
        "izvor": row["source_page"],
        "licenca": row["license_ref"],
    }
    results.append(result)
    im = Image.open(DS / "images" / row["file"]).convert("RGB")
    raw = im.copy()
    d = ImageDraw.Draw(im)
    w = max(2, round(im.width / 450))
    d.rectangle(row["bbox_xyxy"], outline="#30d9ab", width=w)
    for p in ps:
        d.rectangle(p["bbox_xyxy"], outline="#ffad43", width=w)
    im.thumbnail((1600, 1100))
    im.save(OUT / "overlays" / row["file"], quality=91)
    crop = raw.crop(row["bbox_xyxy"])
    crop.thumbnail((600, 200))
    crop.save(OUT / "plate_crops" / row["file"], quality=94)
    original = "../../datasets/internet_eval_2026-12-12/images/" + row["file"]
    source = f'<a href="{esc(row["source_page"])}" target="_blank" rel="noopener">Izvor</a>'
    license_link = f'<a href="{esc(row.get("license_url") or "https://github.com/openalpr/benchmarks/blob/master/LICENSE")}" target="_blank" rel="noopener">{esc(row["license_ref"])}</a>'
    ambiguity = (
        '<p class="note">Završna slova M/W nisu pouzdano određena. Ne ulazi u nazivnik točnosti OCR-a.</p>'
        if not row["readable"]
        else ""
    )
    cards.append(f'''<article data-condition="{esc(row["primary_condition"])}" data-success="{str(success).lower()}" data-readable="{str(row["readable"]).lower()}" data-search="{esc((row["id"] + " " + (row["text_key"] or "") + " " + (key or "")).lower())}">
<div class="top"><b>{row["id"]}</b><span>{esc(labels[row["primary_condition"]])}</span></div>
<a href="{original}" target="_blank"><img class="photo" src="{original}" alt="{row["id"]}: {esc(labels[row["primary_condition"]])}" loading="lazy"></a>
<div class="body"><span class="verdict" style="color:{colour}">{verdict}</span><dl><dt>Referenca</dt><dd>{esc(row["text_key"] or "Nesigurna: W80 M??")}</dd><dt>Aplikacija</dt><dd>{esc(key or "Bez očitanja")}</dd><dt>Prag kvalitete</dt><dd>{"Prihvaćeno" if accepted else "Odustajanje"}</dd><dt>IoU / vrijeme</dt><dd>{overlap:.2f} / {rec["total_ms"]:.0f} ms</dd></dl>
<a href="plate_crops/{row["file"]}" target="_blank"><img class="plate" src="plate_crops/{row["file"]}" alt="Izrez tablice za vizualnu provjeru" loading="lazy"></a>{ambiguity}
<div class="links"><a href="{original}" target="_blank">Cijela slika ↗</a><a href="overlays/{row["file"]}" target="_blank">Okviri detekcije ↗</a>{source}</div><details><summary>Autor i licenca</summary><p>{esc(plain(row.get("author")) or "OpenALPR benchmark — autor pojedine fotografije nije zasebno naveden u anotaciji.")}</p><p>{license_link}</p><p>{esc(row["notes"])}</p></details></div></article>''')
with (OUT / "rezultati_po_slici.csv").open("w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=list(results[0]))
    wr.writeheader()
    wr.writerows(results)
(OUT / "rezultati_po_slici.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
readable = metrics["overall_readable_only"]
em = readable["e2e_plate_accuracy"]
det = metrics["overall_all_samples"]["detection_primary"]
lat = metrics["latency"]["warm"]["total"]
options = "".join(f'<option value="{esc(k)}">{esc(v)}</option>' for k, v in labels.items())
page = """<!doctype html><html lang="hr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Prolaz · 35 stvarnih fotografija</title><style>
:root{color-scheme:dark;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#0b1220;color:#e8edf5}*{box-sizing:border-box}body{margin:0}header,main{max-width:1450px;margin:auto;padding:28px}header{padding-bottom:8px}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-1.6px;margin:12px 0}p{line-height:1.55;color:#b1bed3;max-width:1000px}a{color:#8ac8ff;text-decoration:none}a:hover{text-decoration:underline}.eyebrow{letter-spacing:2px;color:#42dab2;font-size:12px;font-weight:700}.stats{display:flex;flex-wrap:wrap;gap:12px;margin:24px 0}.stat{background:#152238;border:1px solid #293a52;border-radius:12px;padding:17px 24px;min-width:170px}.stat b{font-size:29px;display:block}.stat span{color:#b1bed3;font-size:13px}.toolbar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:20px}input,select{background:#152238;color:inherit;border:1px solid #334760;border-radius:8px;padding:11px;font-size:14px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:22px}article{border:1px solid #2a3b54;border-radius:15px;overflow:hidden;background:#111e30}.top{display:flex;gap:12px;align-items:center;padding:13px 18px;font-size:14px}.top b{color:#8ac8ff}.top span{color:#bdc9dc}.photo{width:100%;height:265px;object-fit:contain;display:block;background:#080e18}.body{padding:18px}.verdict{font-weight:700}dl{display:grid;grid-template-columns:125px 1fr;gap:8px;font-size:14px}dt{color:#9eafc6}dd{margin:0;font-variant-numeric:tabular-nums;font-weight:600}.plate{width:auto;max-width:100%;height:64px;object-fit:contain;display:block;background:#080e18;margin:15px 0}.links{display:flex;flex-wrap:wrap;gap:15px;font-size:13px}details{margin-top:16px;border-top:1px solid #2a3b54;padding-top:12px;font-size:12px}summary{cursor:pointer;color:#a9bad1}.note{font-size:13px;color:#f8bf5c}footer{max-width:1450px;margin:auto;padding:28px;color:#98abc5;font-size:13px}[hidden]{display:none!important}@media(max-width:600px){header,main{padding:18px}.grid{grid-template-columns:1fr}.stat{min-width:140px;padding:14px}}
</style><header><div class="eyebrow">PROLAZ / EMPIRIJSKA EVALUACIJA / 12. 12. 2026.</div><h1>35 stvarnih prizora. Stvarna očitanja.</h1><p>Preuzete internetske fotografije, lokalno testirane postojećom macOS aplikacijom na cijelim kadrovima. Klik na fotografiju otvara datoteku u punoj preuzetoj rezoluciji. Zeleni okvir na dodatnom prikazu označava referencu, narančasti predikciju.</p>"""
page += f"""<div class="stats"><div class="stat"><b>35</b><span>stvarnih fotografija</span></div><div class="stat"><b>{em["exact_matches"]}/{em["total_gt_plates"]}</b><span>točno očitano i prihvaćeno · {em["rate"] * 100:.1f}%</span></div><div class="stat"><b>{det["tp"]}/35</b><span>ciljnih tablica detektirano · IoU ≥ 0,50</span></div><div class="stat"><b>{lat["p50_ms"]:.0f} ms</b><span>medijan obrade kadra nakon zagrijavanja</span></div></div>"""
page += (
    """<p class="note">34 tablice imaju referentnu oznaku za OCR. Na T33 završna slova nisu jednoznačna, pa je ona uključena u detekciju i prikazana zasebno. T32 je provjerena prema izričitoj oznaci autora fotografije; povijest korekcije je sačuvana. Točnost na ovom malom prigodnom skupu ne opisuje sve prometne uvjete.</p><p><a href="REZULTATI.md">Izvještaj</a> · <a href="rezultati_po_slici.csv">Rezultati CSV</a> · <a href="../../datasets/internet_eval_2026-12-12/sources.json">Izvori i licence</a></p></header><main><div class="toolbar"><input id="search" type="search" placeholder="Traži ID ili oznaku…" aria-label="Pretraži slike"><select id="condition" aria-label="Uvjet snimanja"><option value="">Svi uvjeti</option>"""
    + options
    + """</select><select id="outcome" aria-label="Ishod"><option value="">Svi ishodi</option><option value="ok">Točno</option><option value="errors">Pogreške i odustajanja</option><option value="uncertain">Nesigurna referenca</option></select><span id="count"></span></div><div class="grid">"""
    + "".join(cards)
    + """</div></main><footer>Izvori: OpenALPR benchmarks i Wikimedia Commons. Izvor i licenca navedeni su uz svaku fotografiju. Prikazi s okvirima i izrezi služe provjeri; model je dobio puni preuzeti kadar bez referentnih oznaka. Uvjeti nisu generirani. Galerija radi lokalno bez interneta.</footer><script>
const search=document.querySelector('#search'),condition=document.querySelector('#condition'),outcome=document.querySelector('#outcome'),cards=[...document.querySelectorAll('article')];function filter(){let n=0;for(const c of cards){const ok=c.dataset.success==='true',read=c.dataset.readable==='true';const show=c.dataset.search.includes(search.value.toLowerCase().trim())&&(!condition.value||c.dataset.condition===condition.value)&&(!outcome.value||(outcome.value==='ok'&&ok)||(outcome.value==='errors'&&!ok&&read)||(outcome.value==='uncertain'&&!read));c.hidden=!show;if(show)n++;}document.querySelector('#count').textContent=n+' / 35 slika';}for(const el of [search,condition,outcome])el.addEventListener('input',filter);filter();
</script></html>"""
)
(OUT / "galerija.html").write_text(page)
# Three sheets show every chosen original photo, without cropping its field of view.
for page_no in range(3):
    subset = rows[page_no * 12 : (page_no + 1) * 12]
    sheet = Image.new("RGB", (1440, 1690), "#0b1220")
    d = ImageDraw.Draw(sheet)
    d.text((24, 16), f"PROLAZ · Internet skup · {page_no + 1}/3", fill="#e8edf5", font=big)
    d.text(
        (24, 57),
        "Izvorni puni kadrovi · GT = referenca · OCR = rezultat aplikacije",
        fill="#b1bed3",
        font=font,
    )
    for j, row in enumerate(subset):
        x = 24 + (j % 3) * 472
        y = 100 + (j // 3) * 392
        rec = results[page_no * 12 + j]
        d.rounded_rectangle((x, y, x + 448, y + 375), radius=12, fill="#142236")
        im = Image.open(DS / "images" / row["file"]).convert("RGB")
        im.thumbnail((424, 268))
        sheet.paste(im, (x + 12 + (424 - im.width) // 2, y + 40 + (268 - im.height) // 2))
        d.text(
            (x + 12, y + 10),
            row["id"] + " · " + labels[row["primary_condition"]],
            fill="#b9daf7",
            font=small,
        )
        color = (
            "#93a4bc"
            if not row["readable"]
            else "#43dfae"
            if rec["e2e_tocno_prihvaceno"]
            else "#ffb369"
        )
        d.text(
            (x + 12, y + 314),
            "GT: " + (row["text_key"] or "W80 M?? (nesigurno)"),
            fill="#e8edf5",
            font=font,
        )
        d.text(
            (x + 12, y + 341),
            "OCR: " + (rec["ocr"] or "—") + (" · odustajanje" if not rec["prihvaceno"] else ""),
            fill=color,
            font=font,
        )
    sheet.save(OUT / f"odabrane_slike_{page_no + 1}.jpg", quality=93)
print("Gallery, 35 per-image records, overlays and 3 review sheets written.")
print("Readable E2E:", em["exact_matches"], "/", em["total_gt_plates"])
