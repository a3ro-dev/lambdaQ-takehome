import pymupdf
import pytesseract
import ollama
import json

from PIL import Image
from io import BytesIO


def pdf_to_text(path):
    pages = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text(sort=True).strip()

            if len(text) < 50:
                pix = page.get_pixmap(dpi=300)
                image = Image.open(BytesIO(pix.tobytes("png")))
                text = pytesseract.image_to_string(image)

            pages.append(text)

    return "\n\n".join(pages)


def extract_fields(text):
    prompt = """
    Extract information from the resume below.

    Return JSON with these fields:
    {
        "name": "",
        "email": "",
        "YoE": "",
        "skills": [],
        "final_name": "",
        "final_email": ""
    }

    Keep skills as individual words or short phrases.
    Calculate experience without counting overlapping jobs twice.
    Preserve the original name and email.
    Use "not provided" for missing or placeholder final fields.
    Never invent information.

    Resume:
    """ + text

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={
            "temperature": 0,
            "num_predict": 1024,
            "num_ctx": 4096
        }
    )

    return json.loads(response.message.content)


def main():
    text = pdf_to_text("resume/r01.pdf")
    result = extract_fields(text)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()