"""Đổi output.jsonl của job sang một mảng JSON bằng luồng đọc."""

import argparse
import json
from pathlib import Path

from .jsonl_exporter import read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    with args.destination.open("x", encoding="utf-8") as stream:
        stream.write("[")
        separator = "\n"
        for row in read_rows(args.source):
            stream.write(separator)
            json.dump(row, stream, ensure_ascii=False)
            separator = ",\n"
        stream.write("\n]\n")


if __name__ == "__main__":
    main()
