"""Picks our places out of the Met Office's free UK forecast files and writes one small table.
Run: pip install h5py numpy ; python3 pick.py out/forecast.json     No account or key needed.

Weather: UK 2 km model. The newest finished run covers about 2 days; the newest long run (03:00 or 15:00) carries on to 5 days.
Sea: wave height, direction and period, and sea surface temperature, 1.5 km, at the nearest sea point (km = how far that point is).
British Crown copyright, the Met Office, CC BY-SA 4.0. The table made here is under the same licence."""
import concurrent.futures as cf, datetime as dt, io, json, math, os, re, sys, threading, time, urllib.parse, urllib.request
import h5py, numpy as np
import parts
S3 = 'https://met-office-%s-model-data.s3.eu-west-2.amazonaws.com/'; AIR, WAVE, SEA = S3 % 'atmospheric', S3 % 'nws-wave', S3 % 'nws-ocean'
HERE = os.path.dirname(os.path.abspath(__file__)); PLACES = json.load(open(os.path.join(HERE, 'places.json'))); IDS = list(PLACES)
NOW = dt.datetime.now(dt.timezone.utc); HDF = threading.Lock()  # the HDF5 library reads one file at a time; the downloads run side by side

def get(url):
    for k in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read()
        except Exception:
            if k == 3: raise
            time.sleep(2**k)
def ls(base, prefix):
    out, tok = [], None
    while True:
        t = get(f'{base}?list-type=2&prefix={prefix}' + (f'&continuation-token={urllib.parse.quote(tok, safe="")}' if tok else '')).decode()
        out += re.findall(r'<Key>([^<]*)</Key>', t); m = re.search(r'<NextContinuationToken>([^<]*)', t)
        if not m: return out
        tok = m[1]

# ---- weather
ACC = {'rain': 'rainfall', 'snow': 'snowfall', 'hail': 'hail_fall', 'flash': 'lightning_flash'}  # totals over the hour, or 3 hours, before the time
VARS = {'temp': 'temperature_at_screen_level', 'wind': 'wind_speed_at_10m', 'gust': 'wind_gust_at_10m', 'dir': 'wind_direction_at_10m', 'cloud': 'cloud_amount_of_total_cloud', 'fog': 'fog_fraction_at_screen_level', 'hum': 'relative_humidity_at_screen_level'}
def run_files(run):
    """{variable: {hours ahead: file}} for the whole hours of one run, or None if it hasn't finished arriving."""
    out = {}; names = {v: k for k, v in VARS.items()} | {f'{v}_accumulation-PT0{n}H': k for k, v in ACC.items() for n in (1, 3)}
    for k in ls(AIR, f'uk-deterministic-2km/{run:%Y%m%dT%H%MZ}/'):
        m = re.search(r'-PT(\d+)H00M-(.+)\.nc$', k)
        if m and m[2] in names: out.setdefault(names[m[2]], {})[int(m[1])] = k
    end = 120 if run.hour in (3, 15) else 54; steps = [*range(55)] + [*range(57, end+1, 3)]
    ok = all(set(steps) <= set(out.get(v, ())) for v in VARS) and all(set(steps[1:] if v in ('rain', 'snow') else steps[1:55]) <= set(out.get(v, ())) for v in ACC)
    return {v: {h: k for h, k in f.items() if h in steps} for v, f in out.items()} if ok else None
def laea(lat, lon):
    R, p0, l0, y, x = 6371229, math.radians(54.9), math.radians(-2.5), math.radians(lat), math.radians(lon); c = math.sqrt(2/(1+math.sin(p0)*math.sin(y)+math.cos(p0)*math.cos(y)*math.cos(x-l0)))
    return R*c*math.cos(y)*math.sin(x-l0), R*c*(math.cos(p0)*math.sin(y)-math.sin(p0)*math.cos(y)*math.cos(x-l0))
CELL = {}
def air(key):
    d = get(AIR+key)
    with HDF, h5py.File(io.BytesIO(d)) as f:
        X, Y = f['projection_x_coordinate'][:], f['projection_y_coordinate'][:]
        if not CELL:
            g = f['lambert_azimuthal_equal_area'].attrs; assert abs(float(np.ravel(g['latitude_of_projection_origin'])[0])-54.9) < 1e-6 and abs(float(np.ravel(g['longitude_of_projection_origin'])[0])+2.5) < 1e-6, 'the map grid has changed'
            P = [laea(*PLACES[i]) for i in IDS]; CELL['j'] = [int(abs(Y-y).argmin()) for _, y in P]; CELL['i'] = [int(abs(X-x).argmin()) for x, _ in P]; CELL['size'] = (len(Y), len(X))
        assert CELL['size'] == (len(Y), len(X)); v = next(o for n, o in f.items() if o.ndim == 2 and 'bnds' not in n)
        j0, j1, i0, i1 = min(CELL['j']), max(CELL['j'])+1, min(CELL['i']), max(CELL['i'])+1; a = v[j0:j1, i0:i1]
        return int(f['time'][()]), [float(a[j-j0, i-i0]) for j, i in zip(CELL['j'], CELL['i'])]
def weather(pool):
    runs = [NOW.replace(minute=0, second=0, microsecond=0)-dt.timedelta(hours=k) for k in range(2, 40)]; near = far = None
    for r in runs:  # newest first
        if r.hour % 3 or near and r.hour not in (3, 15): continue
        f = run_files(r)
        if f and not near: near = (r, f)
        if f and r.hour in (3, 15): far = (r, f); break
    if not near or not far: raise SystemExit('No finished weather run found')
    want = {}
    for r, f in (far, near):  # the newer run is written second, over the older one
        for v, hours in f.items():
            for h, k in hours.items(): want[v, int(r.timestamp())+h*3600] = k
    now = int(NOW.timestamp())//3600*3600; want = {q: k for q, k in want.items() if q[1] >= now}; got = {}
    for (q, k), (t, a) in zip(want.items(), pool.map(air, want.values())): assert t == q[1], k; got[q] = a
    T = sorted({t for v, t in got if v == 'temp'}); at = lambda v, t, n: got[v, t][n] if (v, t) in got else None; rows = {}
    T = [t for t in T if all((v, t) in got for v in VARS)]
    for n, i in enumerate(IDS):
        rows[i] = []
        for a, b in zip(T, T[1:]):  # rain and storms are for the hours that follow the time shown
            hrs = (b-a)//3600; amount = lambda v: max(0, (at(v, b, n) or 0)*1000/hrs)
            c, w, hum = at('temp', a, n)-273.15, at('wind', a, n), at('hum', a, n); hum = hum/100 if hum > 1.5 else hum
            rain, snow, hail, cloud = amount('rain'), amount('snow'), amount('hail'), at('cloud', a, n); wet = rain+snow+hail
            sky = 'storm' if (at('flash', b, n) or 0)*4e6 >= 1 else 'hail' if hail > .2 and hail > rain else 'sleet' if snow > .1 and rain > .1 else 'snow' if snow > .1 else 'rain' if wet >= 2 else 'drizzle' if wet >= .1 else 'fog' if at('fog', a, n) >= .5 else 'clear' if cloud < .25 else 'some' if cloud < .75 else 'cloud'
            kmh = w*3.6; feels = 13.12+.6215*c-11.37*kmh**.16+.3965*c*kmh**.16 if c <= 10 and kmh > 4.8 else c if c <= 10 else c+.33*hum*6.105*math.exp(17.27*c/(237.7+c))-.7*w-4
            rows[i].append([a, sky, round(c, 1), round(feels), round(wet, 1), round(w*2.23694), round(at('gust', a, n)*2.23694), round(at('dir', a, n)) % 360])
    return {'run': int(near[0].timestamp()), 'longRun': int(far[0].timestamp()), 'cols': ['t', 'sky', 'tempC', 'feelsC', 'mmPerHour', 'windMph', 'gustMph', 'fromDeg'], 'rows': rows}, len(want)

# ---- sea
def grid(job):
    base, key, name = job; d = get(base+key)
    with HDF, h5py.File(io.BytesIO(d)) as f:
        la = f['latitude' if 'latitude' in f else 'lat'][:]; lo = f['longitude' if 'longitude' in f else 'lon'][:]; ys, xs = zip(*PLACES.values())
        j = np.flatnonzero((la > min(ys)-.05) & (la < max(ys)+.05)); i = np.flatnonzero((lo > min(xs)-.07) & (lo < max(xs)+.07)); v = f[name]
        a = v[:, j[0]:j[-1]+1, i[0]:i[-1]+1]; bad = a == v.attrs['_FillValue'][0]; a = a*float(v.attrs['scale_factor'][0])+float(np.ravel(v.attrs.get('add_offset', 0))[0]); a[bad] = np.nan
        out = []
        for y, x in PLACES.values():
            D = np.hypot((la[j][:, None]-y)*111.2, (lo[i][None, :]-x)*111.2*math.cos(math.radians(y))); D[np.isnan(a).any(0)] = 9e9; q = np.unravel_index(D.argmin(), D.shape); out.append((float(D[q]), a[:, q[0], q[1]]))
        return [int(t) for t in f['time'][:]], out
def table(jobs, pool, names, digits):
    """{place: {'km': distance, 'rows': [[t, value, ...], ...]}} from daily files of one or more variables."""
    val = {i: {} for i in IDS}; km = {}
    for (_, _, name), (T, cells) in zip(jobs, pool.map(grid, jobs)):
        for i, (d, a) in zip(IDS, cells):
            km[i] = max(km.get(i, 0), d)
            for t, x in zip(T, a): val[i].setdefault(t, {})[name] = float(x)
    now = NOW.timestamp()-3600
    return {i: {'km': round(km[i], 1), 'rows': [[t]+[round(r[n], g) for n, g in zip(names, digits)] for t, r in sorted(val[i].items()) if t >= now and len(r) == len(names)]} for i in IDS if km[i] < 4}
def waves(pool):
    W = {'VHM0': 'wave_significant_height', 'VMDR': 'wave_mean_direction', 'VTPK': 'wave_peak_period'}; longest = None
    for k in range(3, 36):
        r = NOW.replace(minute=0, second=0, microsecond=0)-dt.timedelta(hours=k)
        if r.hour % 6: continue
        L = ls(WAVE, f'nws-wave/{r:%Y/%m/%d}/T{r:%H%M}Z/'); jobs = [(WAVE, x, n) for n, w in W.items() for x in L if x.endswith(f'-level_1-{w}.nc')]
        if len(jobs) >= 9 and len(jobs) % 3 == 0: longest = (r, jobs); break
    if not longest: return None
    return {'run': int(longest[0].timestamp()), 'cols': ['t', 'heightM', 'fromDeg', 'peakPeriodS'], 'places': table(longest[1], pool, list(W), (1, 0, 1))}
def sea(pool):
    for k in range(3):
        d = NOW-dt.timedelta(days=k); jobs = [(SEA, x, 'thetao') for x in ls(SEA, f'nws-ocean/{d:%Y/%m/%d}/T0000Z/metoffice_foam1_amm15_NWS_SST_') if int(re.search(r'_hi(\d+)', x)[1]) >= int(f'{NOW:%Y%m%d}')]
        if jobs: t = table(jobs, pool, ['thetao'], (1,)); return {'run': int(d.replace(hour=0, minute=0, second=0).timestamp()), 'cols': ['t', 'tempC'], 'places': {i: {'km': v['km'], 'rows': v['rows'][::3]} for i, v in t.items()}}
    return None

def check(w):
    """Stops a broken table from replacing a good one."""
    assert w['run'] > NOW.timestamp()-24*3600, 'the newest run is over a day old'
    for i, R in w['rows'].items():
        assert len(R) > 40, i
        for t, sky, c, feels, mm, wind, gust, d in R: assert -25 < c < 42 and -45 < feels < 60 and 0 <= mm < 100 and 0 <= wind < 130 and 0 <= gust < 170 and 0 <= d < 360, (i, t)
if __name__ == '__main__':
    t0 = time.time(); out = {'made': int(NOW.timestamp()), 'credit': 'British Crown copyright, the Met Office, licensed under CC BY-SA 4.0. Values picked out for each place, with the sky, feels-like and mph worked out from them.', 'licence': 'https://creativecommons.org/licenses/by-sa/4.0/', 'status': 'Experimental. Not for navigation or safety decisions.'}
    with cf.ThreadPoolExecutor(16) as pool:
        out['weather'], n = weather(pool); check(out['weather']); print('weather', n, 'files', round(time.time()-t0), 's')
        for name, f in (('waves', waves), ('sea', sea)):  # the weather goes out even if one of these fails
            try: out[name] = f(pool)
            except Exception as e: out[name] = None; print(name, 'failed:', repr(e)[:300])
            print(name, round(time.time()-t0), 's')
    p = sys.argv[1]; os.makedirs(os.path.dirname(p) or '.', exist_ok=True); json.dump(out, open(p, 'w'), separators=(',', ':')); print(os.path.getsize(p)//1024, 'KB')
    # one weather table for each part of the coast, with only its own places
    inside = lambda i, b: b[0] <= PLACES[i][1] <= b[2] and b[1] <= PLACES[i][0] <= b[3]; few = {k: v for k, v in out.items() if k not in ('weather', 'waves', 'sea')}
    parts.write(os.path.dirname(p) or '.', 'data', lambda name, part: {**few, 'weather': {**out['weather'], 'rows': {i: r for i, r in out['weather']['rows'].items() if inside(i, part['places'])}}})
