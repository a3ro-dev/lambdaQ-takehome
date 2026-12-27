import json
import sys
from pathlib import Path

from main import clean_fields, pdf_to_text, request_fields


def years_match(actual, target):
    if actual == target:
        return True
    try:
        years = float(actual.removesuffix("+"))
        if target.endswith("+"):
            return years >= float(target[:-1]) - 0.5
        return abs(years - float(target)) <= 0.5
    except ValueError:
        return False


def normalize(field, value):
    if field == "skills":
        return sorted({skill.strip().lower() for skill in value})
    value = str(value).lower().strip()
    if field == "YoE":
        value = value.replace("years", "").replace("year", "").strip()
    return value


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=4), encoding="utf-8")


def evaluate(use_cache=False):
    answers = json.loads(Path("resume/eval.json").read_text())
    raw_predictions = json.loads(Path("raw_predictions.json").read_text()) if use_cache else {}
    scores = dict.fromkeys(["final_name", "final_email", "YoE", "skills"], 0)
    predictions = {}
    failures = []
    strict_years = rounded_years = 0
    true_positives = false_positives = false_negatives = 0

    for key, expected in answers.items():
        path = f"resume/r{int(key[2:]):02d}.pdf"
        print(path, flush=True)
        try:
            text = pdf_to_text(path)
            if not use_cache:
                raw_predictions[key] = request_fields(text)
                save("raw_predictions.json", raw_predictions)
            result = clean_fields(raw_predictions[key].copy(), text)
        except Exception as error:
            print(error)
            result = {"error": str(error)}

        predictions[key] = result
        errors = {}
        for field in scores:
            target = normalize(field, expected[field])
            actual = normalize(field, result.get(field, ""))
            match = actual == target
            if field == "YoE":
                strict_years += match
                rounded_years += years_match(actual, target.removesuffix("+"))
                match = years_match(actual, target)
            elif field == "skills":
                found = set(actual)
                wanted = set(target)
                true_positives += len(found & wanted)
                false_positives += len(found - wanted)
                false_negatives += len(wanted - found)
            if match and "error" not in result:
                scores[field] += 1
            else:
                errors[field] = {"expected": target, "predicted": actual}

        if errors:
            failures.append({"resume": key, "error_count": len(errors), "errors": errors})

    total = len(answers)
    for field, count in scores.items():
        print(f"{field}: {count}/{total} ({count / total:.2%})")

    correct = sum(scores.values())
    field_total = total * len(scores)
    print(f"Strict YoE: {strict_years}/{total}")
    print(f"Overall with rounding only: {(correct - scores['YoE'] + rounded_years) / field_total:.2%}")
    print(f"Overall accuracy: {correct / field_total:.2%}")
    precision = true_positives / max(true_positives + false_positives, 1)
    recall = true_positives / max(true_positives + false_negatives, 1)
    f1 = 2 * true_positives / max(2 * true_positives + false_positives + false_negatives, 1)
    print(f"Skills precision: {precision:.2%}")
    print(f"Skills recall: {recall:.2%}")
    print(f"Skills F1: {f1:.2%}")

    failures.sort(key=lambda row: row["error_count"], reverse=True)
    save("predictions.json", predictions)
    save("failures.json", failures)
    print("Five worst failures:")
    print(json.dumps(failures[:5], indent=2))


if __name__ == "__main__":
    evaluate("--resume" in sys.argv)
