"""Restore relative symlinks copied as text from macOS. Never downloads or touches Q&A."""
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1] / 'models'


def pointer(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200:
        return None
    try:
        value = path.read_text(encoding='utf-8').strip()
    except UnicodeError:
        return None
    if not value.startswith('../') or '\n' in value:
        return None
    target = (path.parent / value).resolve()
    if not target.is_relative_to(ROOT.resolve()):
        raise ValueError('Cache pointer escapes models directory')
    return target


def main():
    restored = 0
    for path in list(ROOT.rglob('*')):
        target = pointer(path)
        if target is None:
            continue
        seen = {path.resolve()}
        while target is not None:
            if target in seen or not target.is_file():
                raise ValueError(f'Broken or circular pointer: {path.name}')
            seen.add(target)
            actual = target
            target = pointer(target)
        temporary = path.with_name(path.name + '.repair')
        try:
            os.link(actual, temporary)
        except OSError:
            shutil.copyfile(actual, temporary)
        os.replace(temporary, path)
        restored += 1
    for name in ['bge-small-en-v1.5', 'bge-reranker-base']:
        for p in (ROOT / f'models--BAAI--{name}' / 'snapshots').glob('*/config.json'):
            json.loads(p.read_text())
    print(f'Restored {restored} cached links; core model configurations are valid JSON.')


if __name__ == '__main__':
    main()
