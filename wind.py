"""Makes wind.json: the forecast wind and rain over each part of the coast in parts.json, sea and land, for the wind map, wind shelter and rain map.
Run: pip install h5py numpy ; python3 wind.py out/wind.json     No account or key needed.

Source: the Met Office's free UK 2 km model, 10 m above the ground. Three runs are laid over each other: the newest long run (03:00 or 15:00, 3-hourly to 5 days), the newest full run (about 2 days, hourly) and the newest hourly run (the next 12 hours).
The readings are blended onto an even latitude and longitude grid, stored as the wind's east and north parts, plus the gusts.
Rain is how hard it falls at that moment, snow and hail included as water: every 15 minutes from 3 hours ago to 36 hours ahead, then hourly, then 3-hourly.
British Crown copyright, the Met Office, CC BY-SA 4.0. The table made here is under the same licence."""
import base64, concurrent.futures as cf, datetime as dt, functools, io, json, math, os, re, sys, time
from pathlib import Path
import h5py, numpy as np
import parts
from pick import AIR, HDF, get, ls

DLAT, DLON = 0.018, 0.028  # about 2 km, the same as the model
GRIDS = {k: (np.arange(p['wind'][1], p['wind'][3], DLAT), np.arange(p['wind'][0], p['wind'][2], DLON)) for k, p in parts.PARTS.items()}  # each part of the coast, see parts.json
ls, DONE = functools.lru_cache(None)(ls), {}  # each list and each file is fetched once, for all the parts
VARS = {'speed': 'wind_speed_at_10m', 'gust': 'wind_gust_at_10m', 'dir': 'wind_direction_at_10m'}
STEP = .3  # metres a second for one unit: speeds up to 38 m/s (74 knots) each way, gusts up to 76 m/s
WET = 20  # rain is stored as 20 x log2(1 + 10 x mm an hour), so light rain keeps its detail: 0 is dry, 20 is 0.1, 69 is 1, 133 is 10 mm an hour
NOW = dt.datetime.now(dt.timezone.utc)


def files(run, need):
    """{(variable, hours ahead): file} for the whole hours of one run, or None if the hours in need haven't all arrived."""
    out = {}
    for k in ls(AIR, f'uk-deterministic-2km/{run:%Y%m%dT%H%MZ}/'):
        m = re.search(r'-PT(\d+)H00M-(.+)\.nc$', k)
        for v, name in VARS.items():
            if m and m[2] == name:
                out[v, int(m[1])] = k
    return {(v, h): out[v, h] for v in VARS for h in need} if all((v, h) in out for v in VARS for h in need) else None


def newest(hours, need):
    for k in range(2, 40):
        r = NOW.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=k)
        if r.hour in hours:
            f = files(r, need)
            if f:
                return r, f
    sys.exit('No finished run found, so the last good table stays.')


def project(lat, lon):
    R, p0, l0 = 6371229, math.radians(54.9), math.radians(-2.5)
    y, x = np.radians(lat), np.radians(lon) - l0
    c = np.sqrt(2 / (1 + math.sin(p0) * np.sin(y) + math.cos(p0) * np.cos(y) * np.cos(x)))
    return R * c * np.cos(y) * np.sin(x), R * c * (math.cos(p0) * np.sin(y) - math.sin(p0) * np.cos(y) * np.cos(x))


def cut(key, name):
    """The time of a file and its readings round one part of the coast, still on the model's own grid."""
    if key not in DONE:
        DONE[key] = read(key)
    t, areas = DONE[key]
    return t, *areas[name]


def read(key):
    """The time of a file and its readings round every part."""
    d = get(AIR + key)
    with HDF, h5py.File(io.BytesIO(d)) as f:
        g = f['lambert_azimuthal_equal_area'].attrs
        assert abs(float(np.ravel(g['latitude_of_projection_origin'])[0]) - 54.9) < 1e-6 and abs(float(np.ravel(g['longitude_of_projection_origin'])[0]) + 2.5) < 1e-6, 'the map grid has changed'
        X, Y = f['projection_x_coordinate'][:].astype(float), f['projection_y_coordinate'][:].astype(float)
        v = next(o for n, o in f.items() if o.ndim == 2 and 'bnds' not in n)
        out = {}
        for name, (LAT, LON) in GRIDS.items():
            px, py = project(*np.meshgrid(LAT, LON, indexing='ij'))
            x, y = (px - X[0]) / (X[1] - X[0]), (py - Y[0]) / (Y[1] - Y[0])
            j0, j1, i0, i1 = int(y.min()), int(y.max()) + 2, int(x.min()), int(x.max()) + 2
            assert j0 >= 0 and i0 >= 0 and j1 <= len(Y) and i1 <= len(X), 'the area runs off the model grid'
            a = v[j0:j1, i0:i1].astype(float)
            assert np.isfinite(a).all() and np.abs(a).max() < 1e4, 'a reading is missing in ' + key
            out[name] = a, x - i0, y - j0
        return int(f['time'][()]), out


def blend(a, x, y):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int); p, q = x - i, y - j
    return (a[j, i] * (1 - p) + a[j, i + 1] * p) * (1 - q) + (a[j + 1, i] * (1 - p) + a[j + 1, i + 1] * p) * q


def rain(pool, runs, x, y, T, name):
    """The rain on the same grid, with times of its own. {time: (run, file)}, newest run wins, as for the wind."""
    want, now = {}, NOW.timestamp()
    for r, _ in runs:
        for k in ls(AIR, f'uk-deterministic-2km/{r:%Y%m%dT%H%MZ}/'):
            m = re.search(r'-PT(\d+)H(\d\d)M-precipitation_rate\.nc$', k)
            if not m:
                continue
            t = int(r.timestamp()) + int(m[1]) * 3600 + int(m[2]) * 60
            if T[0] <= t <= T[-1] and (t in T or now - 3 * 3600 <= t <= now + 36 * 3600) and (t not in want or r >= want[t][0]):
                want[t] = (r, k)
    R = sorted(want); got = list(pool.map(lambda t: cut(want[t][1], name), R))
    assert all(g[0] == t for g, t in zip(got, R)), 'a rain file is for a different time'
    assert R and R[0] <= now and R[-1] >= T[-1] and np.diff(R).max() <= 3 * 3600, 'rain is missing'
    a = np.array([np.maximum(blend(g[1], x, y), 0) for g in got]) * 3.6e6  # metres a second to mm an hour
    assert a.max() < 400, 'more rain than is possible'
    print(f'rain: {len(R)} times, {100 * (a >= .1).mean():.0f}% wet, hardest {a.max():.1f} mm an hour')
    return {'t': R, 'scale': WET, 'r': base64.b64encode(np.clip(np.round(WET * np.log2(1 + 10 * a)), 0, 255).astype('u1').tobytes()).decode()}


def table(pool, name):
    LAT, LON = GRIDS[name]
    near = [*range(13)]
    runs = [newest((3, 15), [*range(55), *range(57, 121, 3)]), newest(range(0, 24, 3), [*range(55)]), newest(range(24), near)]
    want = {}
    for r, f in runs:  # each newer or finer run is written over the one before, but never an older run over a newer one
        for (v, h), k in f.items():
            t = int(r.timestamp()) + h * 3600
            if t not in want or v not in want[t] or r >= want[t][v][0]:
                want.setdefault(t, {})[v] = (r, k)
    first = int(NOW.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()) - 3600  # from midnight, British Summer Time included
    T = sorted(t for t in want if t >= first)
    got = dict(zip([(t, v) for t in T for v in VARS], pool.map(lambda q: cut(want[q[0]][q[1]][1], name), [(t, v) for t in T for v in VARS])))
    U, V, G = [], [], []
    for t in T:
        (ts, s, x, y), (tg, g, _, _), (td, d, _, _) = got[t, 'speed'], got[t, 'gust'], got[t, 'dir']
        assert ts == tg == td == t, 'a file is for a different time'
        a = np.radians(d)  # the direction it blows from
        U.append(blend(-s * np.sin(a), x, y)); V.append(blend(-s * np.cos(a), x, y)); G.append(blend(g, x, y))
    U, V, G = map(np.array, (U, V, G)); top = np.hypot(U, V).max()
    for ok, why in [(T[0] <= NOW.timestamp() <= T[-1] - 3 * 86400, 'covers too few days'), (runs[1][0] > NOW - dt.timedelta(hours=15), 'the newest run is old'),
                    (1 < top < 60, f'fastest is {top:.0f} m/s'), (np.abs(np.diff(T)).max() <= 3 * 3600, 'there is a gap in the times'), (G.max() < 80 and G.min() >= 0, 'a gust is not possible')]:
        if not ok:
            sys.exit(f'The wind does not look right ({why}), so the last good table stays.')
    wet = None
    try:
        wet = rain(pool, runs, *got[T[0], 'speed'][2:], T, name)
    except Exception as e:  # the wind still goes out, and the map says there's no rain forecast
        print('::warning::No rain this time:', e)
    signed = lambda a: base64.b64encode(np.clip(np.round(a / STEP), -127, 127).astype('i1').tobytes()).decode()
    print(f'{len(T)} times to {(T[-1] - NOW.timestamp()) / 86400:.1f} days, {len(LON)} x {len(LAT)} readings, fastest {top * 1.94384:.0f} knots, runs', *(f'{r:%d %H:%M}' for r, _ in runs))
    return {'credit': 'British Crown copyright, the Met Office, licensed under CC BY-SA 4.0', 'licence': 'https://creativecommons.org/licenses/by-sa/4.0/',
            'changed': 'Cut to one part of the coast, blended onto an even grid and rounded', 'status': 'Experimental. Not for navigation or safety decisions.', 'made': int(NOW.timestamp()), 'run': int(runs[2][0].timestamp()),
            't': T, 'lat0': float(LAT[0]), 'lon0': float(LON[0]), 'dlat': DLAT, 'dlon': DLON, 'nx': len(LON), 'ny': len(LAT), 'scale': STEP,
            'u': signed(U), 'v': signed(V), 'gust': base64.b64encode(np.clip(np.round(G / STEP), 0, 255).astype('u1').tobytes()).decode(), **({'rain': wet} if wet else {})}


if __name__ == '__main__':
    t0 = time.time(); out = Path(sys.argv[1])
    with cf.ThreadPoolExecutor(16) as pool:
        parts.write(out.parent, 'wind', lambda name, part: table(pool, name))
    out.write_text((out.parent / 'dorset.json').read_text())  # the address the website used before the map was split
    print(round(time.time() - t0), 's')
