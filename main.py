import calendar
import json
import sys
from datetime import date
from pathlib import Path

import pymupdf
import pytesseract
from groq import Groq
from PIL import Image

MONTHS = tuple(calendar.month_abbr)
NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
PLACEHOLDER_NAMES = {"name", "person", "full name", "first last", "firstname lastname", "your name"}
PLACEHOLDER_USERS = {"", "email", "myemail", "xxxxxx", "name"}


def pdf_to_text(path):
    pages = []

    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = page.get_text(sort=True).strip()

            if len(text) < 50:
                pix = page.get_pixmap(dpi=300)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text = pytesseract.image_to_string(image)

            pages.append(text)

    return "\n\n".join(pages)


def month_index(month, year):
    return int(year) * 12 + MONTHS.index(month[:3].title())


def ongoing_years(text):
    today = date.today()
    end = today.year * 12 + today.month
    in_experience = False
    ongoing = False
    worked_months = set()
    for line in text.splitlines():
        heading = "".join(line.lower().split())
        if heading in ("experience", "workexperience", "professionalexperience", "employment"):
            in_experience = True
            continue
        if heading in ("education", "skills", "technicalskills", "projects", "certifications"):
            in_experience = False
        if not in_experience:
            continue

        words = line.replace("–", "-").replace("—", "-").replace("-", " - ").split()
        for i, word in enumerate(words):
            if word != "-" or i < 2 or i + 1 >= len(words):
                continue
            try:
                start = month_index(words[i - 2], words[i - 1])
                if words[i + 1].lower() == "present":
                    stop = end
                    ongoing = True
                else:
                    stop = month_index(words[i + 1], words[i + 2])
            except (ValueError, IndexError):
                continue
            if 1900 * 12 < start <= end:
                worked_months.update(range(start, min(stop, end) + 1))

    if ongoing and worked_months:
        return round(len(worked_months) / 12, 1)


def clean_contact(result):
    header = result.get("name_and_email") or ""
    name = str(result.get("name") or "").strip()
    if not name and header:
        name = str(header).splitlines()[0].strip().split("  ")[0]
    email = str(result.get("email") or "").strip()
    for word in (email or str(header)).split():
        if "@" in word:
            email = word.strip("|,;<>")
            break
    if not name[:1].isalpha() or name.lower().strip("[]") in PLACEHOLDER_NAMES:
        name = "not provided"

    user, _, domain = email.partition("@")
    if (
        user.lower() in PLACEHOLDER_USERS
        or "." not in domain
        or "@" in domain
        or len(email.split()) != 1
        or domain.startswith(".")
        or domain.endswith(".")
    ):
        email = "not provided"
    return name, email


def clean_years(value, text):
    years = str(value).lower().split(" year", 1)[0].strip()
    if years in NUMBER_WORDS:
        years = str(NUMBER_WORDS.index(years))

    number = years.removesuffix("+")
    if not number.replace(".", "", 1).isdigit():
        return years

    duration = ongoing_years(text)
    if duration is not None and (not years.endswith("+") or duration > float(number)):
        return str(duration)
    return years


def clean_fields(result, text=""):
    name, email = clean_contact(result)
    result["skills"] = clean_skills(result.get("skills") or [])
    result["YoE"] = clean_years(result.get("YoE", ""), text)
    result["final_name"] = name
    result["final_email"] = email
    return result


def clean_skills(lines):
    skills = []
    for line in lines:
        if not isinstance(line, str):
            continue
        label, separator, items = line.partition(":")
        category = label.lower()
        if category == "exploring" or "(learning)" in line.lower():
            continue
        if not separator:
            items = line
        # Some entries describe a single skill after its label.
        elif items.endswith(".") and len(items.split()) > 8:
            items = label
        if category == "languages" and "native" in items.lower():
            continue
        if "(" not in items:
            items = items.replace(", ", "\n")
        for skill in items.splitlines():
            skill = skill.strip().rstrip(".")
            if skill and skill not in skills:
                skills.append(skill)
    return skills


def request_fields(text):
    prompt = f"""
Today is {date.today()}. Read this resume and return one JSON object.
Use four separate keys: "name", "email", "YoE", "skills".
Copy name and email exactly, including placeholders.
YoE: total years as a string without units. Keep + or ranges. If missing,
count employment and internships once, excluding school and projects.
Use today's date for Present. Use "not provided" for missing values.
skills: copy each skill from the skills section as a separate string.
Skip categories, projects and skills still being learned.
"""
    client = Groq(timeout=60, max_retries=8)
    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": text}
        ],
        response_format={"type": "json_object"},
        temperature=0
    )
    result = json.loads(response.choices[0].message.content)
    if not isinstance(result, dict) or not isinstance(result.get("skills"), list):
        raise ValueError("Expected a JSON object with a skills list")
    return result


def extract_fields(text):
    return clean_fields(request_fields(text), text)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("resume/r09.pdf")
    text = pdf_to_text(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8")
    print(json.dumps(extract_fields(text), indent=4))
