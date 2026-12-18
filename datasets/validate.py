import argparse
import json
from pathlib import Path, PurePosixPath

from PIL import Image


def validate(root):
    manifests = {}
    references = set()
    errors = []
    for manifest in sorted((root / 'metadata').glob('*.json')):
        rows = json.loads(manifest.read_text(encoding='utf-8'))
        manifests[manifest.name] = len(rows)
        for number, row in enumerate(rows, 1):
            references_in_row = row.get('edit_image')
            if not isinstance(references_in_row, list) or len(references_in_row) != 3:
                errors.append(f'{manifest.name}:{number}: expected three condition images')
                continue
            for reference in [row.get('image'), *references_in_row]:
                if not isinstance(reference, str):
                    errors.append(f'{manifest.name}:{number}: invalid path')
                    continue
                path = PurePosixPath(reference)
                if not path.parts or path.parts[0] != 'images' or '..' in path.parts:
                    errors.append(f'{manifest.name}:{number}: path outside images/: {reference}')
                    continue
                references.add(reference)
    if not manifests:
        errors.append('No training metadata was found')

    decoded = 0
    stride = max(1, (len(references) + 127) // 128)
    for number, reference in enumerate(sorted(references)):
        path = root / reference
        try:
            if not path.resolve().is_relative_to(root):
                raise ValueError('Image resolves outside the dataset root')
            with Image.open(path) as image:
                image.verify()
            if number % stride == 0:
                with Image.open(path) as image:
                    image.load()
                decoded += 1
        except (OSError, ValueError, SyntaxError) as error:
            errors.append(f'{reference}: {error}')
    return {'manifests': manifests, 'verified_images': len(references),
            'decoded_sample_images': decoded, 'errors': errors}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = validate(args.root.resolve())
    report = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(report + '\n', encoding='utf-8')
    print(report)
    raise SystemExit(bool(result['errors']))
