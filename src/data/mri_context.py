"""Numeric slice indexing for the LGG MRI raster scans."""

from pathlib import Path


def slice_key(image_path):
    path = Path(image_path)
    prefix, _, suffix = path.stem.rpartition('_')
    if prefix != path.parent.name or not suffix.isascii() or not suffix.isdecimal():
        raise ValueError(f'Cannot parse scan and numeric slice index: {path}')
    return path.parent, int(suffix)


def adjacent_paths(image_paths):
    index = {}
    for path in image_paths:
        key = slice_key(path)
        if key in index:
            raise ValueError(f'Duplicate numeric slice: {path}')
        index[key] = path
    result = []
    for path in image_paths:
        scan, number = slice_key(path)
        result.append((index.get((scan, number - 1), path), path,
                       index.get((scan, number + 1), path)))
    return result
