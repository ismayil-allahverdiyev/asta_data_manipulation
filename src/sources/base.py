import shutil
import tarfile
from zipfile import Path


def save_archive_file(
    archive: tarfile.TarFile,
    member: tarfile.TarInfo,
    destinations: set[Path]
) -> bool:
    source = archive.extractfile(member)

    if source is None:
        return False

    with source:
        for destination in destinations:
            with destination.open("wb") as output:
                shutil.copyfileobj(source, output)
                source.seek(0)

    return True