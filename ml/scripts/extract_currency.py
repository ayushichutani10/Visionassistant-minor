"""Verify a currency dataset ZIP and resume extraction without replacing intact files."""

import argparse
import json
import shutil
import stat
import tempfile
import zlib
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def matches(path, member):
    if not path.is_file() or path.stat().st_size != member.file_size:
        return False
    crc = 0
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            crc = zlib.crc32(chunk, crc)
    return crc == member.CRC


def extract(archive, root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        members = [member for member in source.infolist() if not member.is_dir()]
        if not members:
            raise ValueError("The archive contains no files")
        targets = {}
        seen = set()
        for member in members:
            relative = PurePosixPath(member.filename)
            if (
                relative.is_absolute() or ".." in relative.parts or "\\" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)
                or relative.as_posix().casefold() in seen
            ):
                raise ValueError(f"Unsafe or duplicate archive path {member.filename!r}")
            target = root.joinpath(*relative.parts)
            if target.resolve() != target:
                raise ValueError(f"Refusing to extract through a symbolic link at {target}")
            seen.add(relative.as_posix().casefold())
            targets[member.filename] = target

        if damaged := source.testzip():
            raise ValueError(f"Archive CRC check failed at {damaged}")
        pending = [member for member in members if not matches(targets[member.filename], member)]
        largest_backup = max(
            (targets[member.filename].stat().st_size
             for member in pending if targets[member.filename].is_file()),
            default=0,
        )
        needed = sum(member.file_size for member in pending) + largest_backup
        free = shutil.disk_usage(root).free
        if needed > free:
            raise OSError(f"Extraction needs {needed} bytes but only {free} are free")

        preserved = 0
        for member in pending:
            target = targets[member.filename]
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
                temporary = Path(output.name)
                try:
                    with source.open(member) as data:
                        shutil.copyfileobj(data, output)
                    output.close()
                    if not matches(temporary, member):
                        raise OSError(f"Extracted file failed verification: {target}")
                    if target.exists():
                        recovery = root.parent / "processed" / "extraction_recovery"
                        backup = recovery / target.relative_to(root)
                        backup.parent.mkdir(parents=True, exist_ok=True)
                        with tempfile.NamedTemporaryFile(dir=backup.parent, prefix=backup.name + "-", delete=False) as copy:
                            with target.open("rb") as original:
                                shutil.copyfileobj(original, copy)
                        preserved += 1
                    temporary.replace(target)
                finally:
                    temporary.unlink(missing_ok=True)

        expected = set(targets.values())
        extra = sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file() and path not in expected)
        return {
            "archive_crc_verified": True, "archive_files": len(members),
            "archive_uncompressed_bytes": sum(member.file_size for member in members),
            "preexisting_verified_files": len(members) - len(pending),
            "files_extracted_or_repaired": len(pending), "preexisting_mismatches_preserved": preserved,
            "verified_extracted_files": len(members), "extra_files": extra,
            "free_bytes_before_pending_extraction": free, "free_bytes_after_extraction": shutil.disk_usage(root).free,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/archive.zip")
    parser.add_argument("--raw", type=Path, default=Path("ml/datasets/indian_currency/raw"))
    parser.add_argument("--receipt", type=Path, default=Path("ml/datasets/indian_currency/processed/extraction.json"))
    args = parser.parse_args()
    result = extract(args.archive, args.raw)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
