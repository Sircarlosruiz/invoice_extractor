import os
import json
import tempfile
import argparse
from dotenv import load_dotenv
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
from openai import OpenAI

load_dotenv()
client = OpenAI()

SYSTEM_PROMPT = (
    "Eres un analista de datos. Recibirás texto bruto de una factura y debes "
    "extraer campos estructurados y devolver **EXCLUSIVAMENTE** un JSON válido "
    "con este esquema:\n"
    "{\n"
    '  "issuer": {"name": str},\n'
    '  "invoice_num": str|null,\n'
    '  "date": str|null,  # formato ISO si es posible\n'
    '  "coin": str|null,\n'
    '  "subtotal": float|null,\n'
    '  "taxes": float|null,\n'
    '  "total": float|null,\n'
    '  "items": [\n'
    '     {"description": str, "quantity": float|null, "unit_price": float|null, "amount": float|null}\n'
    "  ],\n"
    '  "sender_address": str|null,\n'
    '  "customer_address": str|null,\n'
    '  "observations": str|null\n'
    "}\n"
    "Si un campo no aparece, usa null. No incluyas comentarios ni texto extra."
)


def ocr_from_image(path: str) -> str:
    img = Image.open(path)
    return pytesseract.image_to_string(img, lang="eng+spa")


def ocr_from_pdf(path: str) -> str:
    pages = convert_from_path(path)
    texts = []
    for i, page in enumerate(pages):
        with tempfile.NamedTemporaryFile(suffix=".jpeg", delete=False) as tmp:
            page.save(tmp.name, "PNG")
            texts.append(
                pytesseract.image_to_string(
                    Image.open(tmp.name), lang="eng+spa")
            )
    return "\n".join(texts)


def extract_json_with_llm(raw_text: str) -> dict:
    # Forzamos JSON con respuesta corta y directa
    msg = [
        {"role": "system", "content": SYSTEM_PROMPT},
        # por si el texto es muy largo
        {"role": "user", "content": raw_text[:120000]},
    ]
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=msg,
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    content = resp.choices[0].message.content
    return json.loads(content)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True,
                    help="Ruta a imagen o PDF de la factura")
    ap.add_argument("--out", default="invoice.json",
                    help="Archivo de salida JSON")
    args = ap.parse_args()

    path = args.file
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe: {path}")

    print(">> Ejecutando OCR...")
    if path.lower().endswith(".pdf"):
        raw_text = ocr_from_pdf(path)
    else:
        raw_text = ocr_from_image(path)

    print(">> Llamando a OpenAI para estructurar campos...")
    data = extract_json_with_llm(raw_text)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"✅ Listo. JSON guardado en: {args.out}")
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
