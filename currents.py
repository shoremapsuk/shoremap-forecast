"""Makes currents.json: the forecast tidal currents off each part of the coast in parts.json, from last midnight to about a week ahead, one reading an hour.
Source: Copernicus Marine NWSHELF_ANALYSISFORECAST_PHY_004_013 (surface currents, tides included, about 1.5 km apart).
Usage: currents.py out/currents.json [stand-in.nc]. The login comes from COPERNICUSMARINE_SERVICE_USERNAME and COPERNICUSMARINE_SERVICE_PASSWORD, and is never printed."""
import base64, datetime as dt, json, logging, os, sys
from pathlib import Path
import numpy as np
import parts

PRODUCT, DATASET = 'NWSHELF_ANALYSISFORECAST_PHY_004_013', 'cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT1H-i'
CREDIT = 'Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00054'


def fetch(start, end, box):
    logging.disable(logging.CRITICAL)  # the toolbox's own messages could mention the account
    import copernicusmarine as cm
    try:
        return cm.open_dataset(dataset_id=DATASET, variables=['uo', 'vo'], minimum_longitude=box[0], maximum_longitude=box[2],
                               minimum_latitude=box[1], maximum_latitude=box[3], start_datetime=start, end_datetime=end).load()
    except Exception as e:
        sys.exit(f'The currents could not be fetched ({type(e).__name__}).')  # only the kind of error, for the same reason


def regular(a, name):
    step = float(a[-1] - a[0]) / (len(a) - 1)
    if step <= 0 or np.abs(np.diff(a) - step).max() > step * .02:
        sys.exit(f'The {name} steps are not even, so the table was not made.')
    return step


def table(ds, now):
    ds = ds[['uo', 'vo']].squeeze(drop=True).sortby(['time', 'latitude', 'longitude']).transpose('time', 'latitude', 'longitude')
    lat, lon = ds.latitude.values.astype(float), ds.longitude.values.astype(float)
    t = ds.time.values.astype('datetime64[s]').astype('int64')
    dlat, dlon, step = regular(lat, 'latitude'), regular(lon, 'longitude'), regular(t, 'time')
    u, v = ds.uo.values.astype(float), ds.vo.values.astype(float)
    sea = np.isfinite(u).all(0) & np.isfinite(v).all(0)  # land, and any point with a gap in it, is left out
    cells = np.flatnonzero(sea)  # row by row, south to north, each row west to east
    u, v = u[:, sea], v[:, sea]
    speed = np.hypot(u, v)
    ahead = (t[-1] - now.timestamp()) / 86400
    for ok, why in [(len(cells) >= 100, f'only {len(cells)} sea points'), (t[0] <= now.timestamp(), 'starts in the future'),
                    (ahead >= 3, f'only {ahead:.1f} days ahead'), (speed.size and speed.max() < 6, 'a speed is too high to be true'),
                    (speed.size and speed.max() > .2, 'the water hardly moves')]:
        if not ok:
            sys.exit(f'The currents do not look right ({why}), so the last good table stays.')
    pack = lambda a: base64.b64encode(np.round(a * 100).astype('<i2').tobytes()).decode()
    print(f'{len(cells)} sea points, {len(t)} times, {ahead:.1f} days ahead, fastest {speed.max() * 1.94384:.1f} knots')
    return {'credit': CREDIT, 'changed': 'Cut to one part of the coast and rounded to 1 cm/s', 'product': PRODUCT, 'dataset': DATASET,
            'made': now.strftime('%Y-%m-%dT%H:%MZ'), 't0': int(t[0]), 'dt': int(round(step)), 'nt': len(t), 'lat0': lat[0], 'lon0': lon[0],
            'dlat': dlat, 'dlon': dlon, 'nx': len(lon), 'ny': len(lat), 'scale': .01, 'cells': cells.tolist(), 'uo': pack(u), 'vo': pack(v)}


if __name__ == '__main__':
    now = dt.datetime.now(dt.timezone.utc)
    # from 23:00 the evening before, which is midnight in British Summer Time
    start = now.replace(hour=0, minute=0, second=0, microsecond=0) - dt.timedelta(hours=1)
    out = Path(sys.argv[1])
    if not all(os.getenv('COPERNICUSMARINE_SERVICE_' + k) for k in ('USERNAME', 'PASSWORD')) and len(sys.argv) < 3:
        print('The Copernicus Marine login is not saved in this repository yet, so nothing was fetched.')
        sys.exit(0)

    def make(name, part):
        if len(sys.argv) > 2:
            import xarray
            b = part['currents']
            ds = xarray.open_dataset(sys.argv[2]).sel(longitude=slice(b[0], b[2]), latitude=slice(b[1], b[3]))
        else:
            ds = fetch(start.strftime('%Y-%m-%dT%H:%M:%S'), (start + dt.timedelta(days=8)).strftime('%Y-%m-%dT%H:%M:%S'), part['currents'])
        return table(ds, now)
    parts.write(out.parent, 'currents', make)
    out.write_text((out.parent / 'dorset.json').read_text())  # the address the website used before the map was split
