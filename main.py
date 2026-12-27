import json
import ollama
import pymupdf
import pytesseract

from PIL import Image
from io import BytesIO
from pathlib import Path


model = "qwen2.5:1.5b"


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


def extract_skills(text):
    prompt = """
    Extract individual skills from the resume.
    Return one skill per line.
    Do not return sentences, headings or explanations.

    Example:
    Python
    Linux
    Machine Learning
    """

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ],
        options={"temperature": 0, "num_predict": 512}
    )

    skills = []

    for line in response.message.content.splitlines():
        skill = line.strip().lstrip("-* ").strip()

        if skill and skill not in skills:
            skills.append(skill)

    return skills


def extract_fields(text):
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "email": {"type": "string"},
            "YoE": {"type": "string"}
        },
        "required": ["name", "email", "YoE"]
    }

    prompt = """
    Extract the candidate's name, email and total years
    of professional experience from the resume.

    Preserve names and emails exactly as written.
    Do not count overlapping employment twice.
    Return experience as a number or range in string format.
    Use "not provided" if information is missing.
    Do not invent information.
    """

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ],
        format=schema,
        options={"temperature": 0, "num_predict": 256}
    )

    result = json.loads(response.message.content)

    result["skills"] = extract_skills(text)

    name = result["name"]
    email = result["email"]

    if name.startswith("[") or not name.strip():
        result["final_name"] = "not provided"
    else:
        result["final_name"] = name

    if "@" not in email or email.startswith("["):
        result["final_email"] = "not provided"
    else:
        result["final_email"] = email

    return result


def main():
    path = Path("resume/r01.pdf")

    if path.suffix == ".pdf":
        text = pdf_to_text(path)
    else:
        text = path.read_text(encoding="utf-8")

    result = extract_fields(text)

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()