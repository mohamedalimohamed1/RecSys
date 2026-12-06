
from pathlib import Path
from itertools import islice
import ijson
import json

# ------------------------------------
# CONFIGURATION
# ------------------------------------

DATA_DIR = Path("data")
SAMPLE_COUNT = 3
MAX_PREVIEW = 250


# ------------------------------------
# LOCATE DATASET
# ------------------------------------

raw_dirs = [
    p for p in DATA_DIR.rglob("raw_data")
    if p.is_dir()
]

if not raw_dirs:
    raise FileNotFoundError(
        "Cannot find a raw_data folder inside data/"
    )

RAW_DIR = raw_dirs[0]

print(f"\nDataset location: {RAW_DIR.resolve()}")


# ------------------------------------
# HELPER FUNCTIONS
# ------------------------------------

def format_size(size):
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def shorten(value):
    """Reduce large values for readable output."""
    if isinstance(value, dict):
        return {
            str(k): shorten(v)
            for k, v in islice(value.items(), 6)
        }

    if isinstance(value, list):
        result = [shorten(v) for v in value[:4]]
        if len(value) > 4:
            result.append(f"... {len(value)} total items")
        return result

    if isinstance(value, str):
        return value[:MAX_PREVIEW]

    return value


def inspect_text(path):
    print("\nFormat: TEXT")

    with path.open(
        "r", encoding="utf-8", errors="replace"
    ) as file:

        for i, line in enumerate(
            islice(file, SAMPLE_COUNT), start=1
        ):
            line = line.strip()

            print(f"\nRecord {i}:")
            print(line[:MAX_PREVIEW])

            if "\t" in line:
                print("Detected separator: TAB")
                print("Fields:", line.split("\t")[:10])

            elif "," in line:
                print("Possible separator: COMMA")

            elif " " in line:
                print("Possible separator: SPACE")


def inspect_json(path):
    print("\nFormat: JSON")

    with path.open("rb") as file:
        beginning = file.read(4096).lstrip()

    if not beginning:
        print("Empty file")
        return

    first = chr(beginning[0])

    try:
        with path.open("rb") as file:

            if first == "[":
                print("Top-level structure: ARRAY")
                iterator = ijson.items(file, "item")

                for i, record in enumerate(
                    islice(iterator, SAMPLE_COUNT), start=1
                ):
                    print(f"\nRecord {i}:")

                    if isinstance(record, dict):
                        print("Fields:", list(record.keys()))

                    print(json.dumps(
                        shorten(record),
                        indent=2,
                        ensure_ascii=False,
                        default=str
                    ))

            elif first == "{":
                print("Top-level structure: OBJECT")
                iterator = ijson.kvitems(file, "")

                for i, (key, value) in enumerate(
                    islice(iterator, SAMPLE_COUNT), start=1
                ):
                    print(f"\nEntry {i}:")
                    print("Key:", key)
                    print("Value type:", type(value).__name__)

                    if isinstance(value, dict):
                        print("Fields:", list(value.keys()))

                    print(json.dumps(
                        shorten(value),
                        indent=2,
                        ensure_ascii=False,
                        default=str
                    ))

            else:
                print("Unknown JSON structure")
                print(beginning[:MAX_PREVIEW])

    except (ValueError, ijson.JSONError) as error:
        print("Could not parse as one JSON document.")
        print("It may be JSON Lines.")
        print("Error:", error)


# ------------------------------------
# INSPECT ALL FILES
# ------------------------------------

files = sorted(
    p for p in RAW_DIR.rglob("*")
    if p.is_file()
    and "__MACOSX" not in p.parts
)

print("\n" + "=" * 65)
print("DATASET FILE INVENTORY")
print("=" * 65)

for path in files:
    print(
        f"{path.relative_to(RAW_DIR)} "
        f"| {format_size(path.stat().st_size)}"
    )


print("\n" + "=" * 65)
print("DATASET CONTENT INSPECTION")
print("=" * 65)

for path in files:

    print("\n" + "=" * 65)
    print("FILE:", path.relative_to(RAW_DIR))
    print("SIZE:", format_size(path.stat().st_size))
    print("=" * 65)

    if path.suffix.lower() == ".json":
        inspect_json(path)

    elif path.suffix.lower() in {
        ".txt", ".csv", ".tsv", ".jsonl"
    }:
        inspect_text(path)

    else:
        print("Unsupported file extension:", path.suffix)

print("\nInspection completed.")
