import gzip
import io
import zipfile
from pathlib import Path

from astropy.io import fits

from config import ROOT


def open_member(zip_path: str | Path, member: str) -> fits.HDUList:
    with zipfile.ZipFile(ROOT / zip_path) as zf:
        raw = zf.read(member)
    if member.endswith(".gz"):
        raw = gzip.decompress(raw)
    return fits.open(io.BytesIO(raw), memmap=False)
