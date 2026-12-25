"""Phase 7: drawing and the Gradio app."""
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from seqeval.metrics.sequence_labeling import get_entities
from .config import *
from .data import *
from .model import SREModel

COLOR = {"QUESTION": (42, 111, 219), "ANSWER": (22, 145, 92), "HEADER": (222, 110, 20), "O": (150, 150, 150)}
ERR = (214, 39, 40)


class Predictor:
    """Loads one of OUR checkpoints (config hash checked) without retraining."""
    def __init__(self, ckpt, device=None):
        from transformers import AutoProcessor
        s = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.cfg = Config(**s["cfg"]); assert s["hash"] == self.cfg.hash(), "checkpoint was not made by this code version"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = AutoProcessor.from_pretrained(self.cfg.model_name, revision=self.cfg.model_rev, apply_ocr=False)
        self.model = SREModel(self.cfg, pretrained=False); self.model.load_state_dict(s["model"]); self.model.float().to(self.device).eval()
        self.enc = Encoder(self.processor.tokenizer, self.cfg); self.info = f"{self.cfg.tag}, epoch {s['epoch']}, dev known F1 {s['dev_known']:.2f}"

    @torch.no_grad()
    def __call__(self, doc):
        b = collate([(0, doc)], [(doc.words, doc.boxes, list(range(len(doc))))], self.enc, self.device)
        with torch.autocast(self.device.type, torch.float16 if self.device.type == "cuda" else torch.bfloat16, enabled=self.cfg.amp):
            return self.model(b)[1].argmax(1).tolist()


def draw(doc, labels, wrong=None):
    im = doc.image.convert("RGB"); d = ImageDraw.Draw(im, "RGBA"); W, H = im.size
    boxes = {}
    for i, y in enumerate(labels):
        boxes.setdefault((doc.boxes[i], LABELS[y].split("-")[-1]), []).append(i)
    for (b, t), idx in boxes.items():
        x0, y0, x1, y1 = b[0] * W / 1000, b[1] * H / 1000, b[2] * W / 1000, b[3] * H / 1000
        x1, y1 = max(x1, x0 + 2), max(y1, y0 + 2)
        bad = wrong is not None and any(wrong[i] for i in idx)
        d.rectangle((x0, y0, x1, y1), fill=(*COLOR[t], 45), outline=(*(ERR if bad else COLOR[t]), 255), width=3 if bad else 1)
    return im


def entities(doc, labels):
    out = {"QUESTION": [], "ANSWER": [], "HEADER": []}
    for t, s, e in get_entities([LABELS[y] for y in labels]): out[t].append(" ".join(doc.words[s:e + 1]))
    return out


def side_by_side(doc, pred):
    """Left: ground truth. Right: prediction, wrong words outlined in red."""
    a, b = draw(doc, doc.gold), draw(doc, pred, [x != y for x, y in zip(doc.gold, pred)])
    W, H = a.size; im = Image.new("RGB", (2 * W + 20, H + 34), "white"); im.paste(a, (0, 34)); im.paste(b, (W + 20, 34))
    d = ImageDraw.Draw(im); f = ImageFont.load_default(size=16); d.text((6, 7), "Ground truth", "black", f)
    x = W + 26
    for t, c in [("Prediction:", (0, 0, 0)), *[(k.lower(), v) for k, v in COLOR.items() if k != "O"], ("other", COLOR["O"]), ("wrong", ERR)]:
        d.text((x, 7), t, c, f); x += d.textlength(t, f) + 12
    return im


def ocr_doc(image):
    """Uploaded page -> Tesseract words. Words of a line share one box (as in FUNSD) and a wide gap starts a new box."""
    import pytesseract
    im = image.convert("RGB"); W, H = im.size
    t = pytesseract.image_to_data(im, output_type=pytesseract.Output.DICT); segs = []; prev = None
    for i, w in enumerate(t["text"]):
        if not w.strip() or float(t["conf"][i]) < 0: continue
        b = [t["left"][i], t["top"][i], t["left"][i] + t["width"][i], t["top"][i] + t["height"][i]]
        line = (t["block_num"][i], t["par_num"][i], t["line_num"][i])
        if prev and prev[0] == line and b[0] - prev[1][2] < 1.5 * (b[3] - b[1]): segs[-1].append((w, b))
        else: segs.append([(w, b)])
        prev = (line, b)
    words, boxes = [], []
    for s in segs:
        q = np.array([b for _, b in s]); u = (q[:, 0].min(), q[:, 1].min(), q[:, 2].max(), q[:, 3].max())
        u = tuple(int(max(0, min(1000, 1000 * v / z))) for v, z in zip(u, (W, H, W, H)))
        for w, _ in s: words.append(w.strip()); boxes.append(u)
    return im, words, boxes


def upload_doc(image, predictor):
    im, words, boxes = ocr_doc(image)
    if not words: return None
    return Doc(id="upload", split="upload", words=words, boxes=boxes, gold=None, image=im, size=im.size,
               pixels=predictor.processor.image_processor(im, return_tensors="pt")["pixel_values"][0])


def build_app(predictor, test_docs):
    import gradio as gr
    table = lambda e: [[t.title(), x] for t in ("HEADER", "QUESTION", "ANSWER") for x in e[t]]
    def page(i):
        doc = test_docs[int(i)]; p = predictor(doc); bad = [(w, LABELS[g], LABELS[y]) for w, g, y in zip(doc.words, doc.gold, p) if g != y]
        return side_by_side(doc, p), table(entities(doc, p)), [list(b) for b in bad], f"{len(doc) - len(bad)} of {len(doc)} words correct on this page"
    def upload(im):
        if im is None: return None, []
        doc = upload_doc(im, predictor)
        if doc is None: return im, []
        p = predictor(doc); return draw(doc, p), table(entities(doc, p))
    with gr.Blocks(title="SRE document key information extraction") as app:
        gr.Markdown(f"## Class-missing key information extraction on FUNSD\nModel: {predictor.info}. HEADER was never labeled during training.")
        with gr.Tab("FUNSD test page"):
            with gr.Row():
                s = gr.Slider(0, len(test_docs) - 1, value=0, step=1, label="Test page"); r = gr.Button("Random page")
            m = gr.Textbox(label="Result", interactive=False); o = gr.Image(label="Ground truth and prediction")
            with gr.Row():
                e = gr.Dataframe(headers=["Type", "Extracted text"], label="Extracted text"); x = gr.Dataframe(headers=["Word", "True", "Predicted"], label="Errors")
            s.change(page, s, [o, e, x, m]); app.load(page, s, [o, e, x, m])
            r.click(lambda: random.randrange(len(test_docs)), None, s)
        with gr.Tab("Upload a page"):
            gr.Markdown("Words are read with Tesseract. OCR mistakes and different box shapes will lower the quality.")
            u = gr.Image(type="pil", label="Page image"); b = gr.Button("Extract"); uo = gr.Image(label="Prediction"); ue = gr.Dataframe(headers=["Type", "Extracted text"])
            b.click(upload, u, [uo, ue])
    return app
