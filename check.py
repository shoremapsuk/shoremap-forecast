"""One-off check: sea level and currents every 15 minutes at a few points, to compare the forecast's clock with tide gauges."""
import json, logging, os, sys
import numpy as np
logging.disable(logging.CRITICAL)
import copernicusmarine as cm
a, b = '2026-12-26T00:00:00', '2026-12-30T00:00:00'
box = dict(minimum_longitude=-2.55, maximum_longitude=-1.75, minimum_latitude=50.44, maximum_latitude=50.74)
try:
    h = cm.open_dataset(dataset_id='cmems_mod_nws_phy-ssh_anfc_1.5km-2D_PT15M-i', variables=['zos'], start_datetime=a, end_datetime=b, **box).load()
    c = cm.open_dataset(dataset_id='cmems_mod_nws_phy-cur_anfc_1.5km-2D_PT15M-i', variables=['uo', 'vo'], start_datetime=a, end_datetime=b, **box).load()
except Exception as e:
    sys.exit(type(e).__name__)
def near(d, v, la, lo):
    q = d[v].squeeze(drop=True); m = np.isfinite(q.values).all(0)
    LA, LO = np.meshgrid(d.latitude.values, d.longitude.values, indexing='ij'); r = np.where(m, (LA-la)**2+((LO-lo)*.635)**2, 9)
    i, j = np.unravel_index(r.argmin(), r.shape); return i, j, [round(float(x), 3) for x in q.values[:, i, j]]
o = {'t0h': str(h.time.values[0]), 't0c': str(c.time.values[0]), 'nh': h.sizes['time'], 'nc': c.sizes['time']}
for k, la, lo in [('Weymouth', 50.608, -2.44), ('Bournemouth', 50.71, -1.875)]: o[k] = near(h, 'zos', la, lo)[2]
for k, la, lo in [('StAlbans', 50.555, -2.06), ('Bill', 50.48, -2.455), ('Anvil', 50.575, -1.94)]:
    o[k+'_u'] = near(c, 'uo', la, lo)[2]; o[k+'_v'] = near(c, 'vo', la, lo)[2]
print('CHECK'+json.dumps(o, separators=(',', ':')))
