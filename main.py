import pymupdf
import ollama
import json
from datetime import datetime
model = "seriouswebby/paddleocr-vl-1.6"
def pdf_to_text(pdf_path):
    pages = []
    with pymupdf.open(pdf_path) as pdf:
        for page in pdf:
            image = page.get_pixmap(dpi=200).tobytes("png")

            response = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": "OCR:",
                        "images": [image]
                    }
                ],
                options={"temperature": 0.1}
            )
            pages.append(response.message.content.strip())
    return "\n\n".join(pages)
#-----------
def extract_fields(text):
    prompt = """
Extract resume fields from the provided text.

FOLLOW THESE INSTRUCTIONS:
- Preserve the original name and email exactly, including brackets.
- Never generate an email from a placeholder.
- For missing or placeholder names and emails, set their corresponding final fields to "not provided".
- Extract individual skills, tools, languages and technologies.
- Each skill must be a short phrase, not a sentence.
- Do not include project titles or descriptions.
- Remove duplicate skills.
- Preserve experience ranges and qualifiers.
- Return "not provided" if total experience cannot be determined.

Example:
"Experienced in Python, C++ and MATLAB for data processing."

Correct skills:
["Python", "C++", "MATLAB", "data processing"]

Return JSON in this structure:

{
    "name": "",
    "email": "",
    "YoE": "",
    "skills": [],
    "final_name": "",
    "final_email": ""
}

Resume:
""" + text

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={
            "temperature": 0,
            "seed": 42
        }
    )

    return json.loads(response.message.content)

if __name__ == "__main__":
    text = pdf_to_text("resume/r01.pdf")
    result = extract_fields(text)

    print(json.dumps(result, indent=4))