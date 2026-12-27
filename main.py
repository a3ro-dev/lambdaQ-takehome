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
    prompt = f"""
Extract the following fields from this resume:
{{
    "name": "",
    "email": "",
    "YoE": "",
    "skills": [],
    "final_name": "",
    "final_email": ""
}}
do not invent information.
do not double-count overlapping work experience.
use "not provided" for missing or placeholder final fields.
today's date {datetime.now().strftime("%Y-%m-%d")}.
preserve explicitly stated experience ranges [current job - first job and express them as years of experience (YoE) in the final output].
Resume:
{text}
"""

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0.1}
    )

    return json.loads(response.message.content)

if __name__ == "__main__":
    text = pdf_to_text("resume/r01.pdf")
    result = extract_fields(text)

    print(json.dumps(result, indent=4))