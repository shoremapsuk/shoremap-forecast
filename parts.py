"""The parts of the coast (parts.json: west, south, east, north for each table) and one table for each of them.
"west" and "east" are today's map cut in two, to try the switch between parts. Take them out once that is done."""
import json, os, urllib.request
from pathlib import Path
PARTS = json.load(open(Path(__file__).resolve().parent/'parts.json'))


def before(branch, name):
    """The table that is online now, for when a new one can't be made. None if there isn't one."""
    try:
        with urllib.request.urlopen(f"https://raw.githubusercontent.com/{os.environ['GITHUB_REPOSITORY']}/{branch}/{name}.json", timeout=60) as r:
            t = r.read().decode(); json.loads(t); return t
    except Exception:
        return None


def write(folder, branch, make):
    """Writes folder/<part>.json for every part. One that goes wrong keeps its last good table, and doesn't stop the others. Stops only if none could be made."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); good = 0
    for name, part in PARTS.items():
        try:
            t = json.dumps(make(name, part), separators=(',', ':')); good += 1
        except (Exception, SystemExit) as e:
            print(name, 'was not made:', str(e)[:300] if isinstance(e, SystemExit) else type(e).__name__); t = before(branch, name)
        if t:
            (folder/f'{name}.json').write_text(t); print(name, len(t)//1024, 'KB')
    if not good:
        raise SystemExit('No table could be made, so the last good ones stay.')
