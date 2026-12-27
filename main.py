import pymupdf
import ollama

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
                options={"temperature": 0}
            )

            pages.append(response.message.content.strip())

    return "\n\n".join(pages)


if __name__ == "__main__":
    text = pdf_to_text("resume/r01.pdf")
    print(text)