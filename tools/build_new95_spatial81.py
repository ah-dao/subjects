"""Build isolated spatial-only 81-feature views for the 414-unit exclusion rule.

Unchanged rows are reused byte-for-byte numerically; restored units are rebuilt
from the same full-population factor sources and raw pixel support.
"""
from pathlib import Path
import sys, json, hashlib, warnings, argparse
warnings.filterwarnings('ignore', category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / '.geo_deps'))
import numpy as np
import pandas as pd
import shapefile, rasterio
from pyproj import CRS, Transformer
from shapely.geometry import shape
from shapely.ops import transform as geo_transform
from scipy.spatial import cKDTree
from src.v3.assemble import FEATURES, STATIC
from src.v3.temporal import compute, NAMES
from src.v3.reference_dates import assign_reference_dates
from src.v3.water_background import WaterHistory, WATER_COLUMNS, SUMMARY_COLUMNS

DROP = ['elevation_mean', 'slope_mean', 'area']
KEPT = [c for c in FEATURES if c not in DROP]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def context_plan(ids, y, folds, cent, outer):
    train = np.flatnonzero(folds != outer)
    positive = train[y[train] == 1]
    negative = train[y[train] == 0]
    distances = cKDTree(cent[positive]).query(cent[negative])[0]
    near, far = negative[distances <= 4000], negative[distances > 4000]
    rng = np.random.RandomState(42 + 1000*outer)
    far = far[rng.rand(len(far)) < .2]
    budget = 4000 - len(positive)
    if len(near) > budget: near = near[rng.permutation(len(near))[:budget]]
    budget -= len(near)
    if len(far) > budget: far = rng.choice(far, size=budget, replace=False)
    keep = np.concatenate([positive, near, far])
    if len(keep) != 4000: raise ValueError('Near/far rule did not supply 4000 candidates')
    assert not np.any(folds[keep] == outer)
    assert set(ids[positive]).issubset(ids[keep])
    return ids[keep].tolist()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'features/new95_spatial81_20261130')
    ap.add_argument('--raw', type=Path, default=ROOT/'tmp/new95_raw/features/v2')
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    population = pd.read_csv(ROOT/'results/station_min_submerged_audit_20261130/new95_population/population_all.csv')
    base = population[population.new_excluded.eq(0)].sort_values('unit_id').reset_index(drop=True)
    ids = base.unit_id.to_numpy(dtype=np.int64)
    y = base.label.to_numpy(dtype=np.int64)
    old = pd.read_csv(ROOT/'splits/v3/spatial5.csv').set_index('unit_id').fold
    restored = ids[~np.isin(ids, old.index)]
    assert len(ids) == 25525 and y.sum() == 661 and len(restored) == 30
    assert len(KEPT) == 81
    prepared = ROOT/'results/pixel_tabpfn_restart_check/results/pixel_bag_repr_v1/prepared'
    with np.load(prepared/'units.npz') as z:
        old_geometry = {int(u):(z['cent'][k],z['area'][k],str(z['county'][k])) for k,u in enumerate(z['unit_id'])}
    old_ids = old.index.to_numpy(dtype=int)
    old_cent = np.array([old_geometry[i][0] for i in old_ids])
    transformer = Transformer.from_crs(4326,32649,always_xy=True).transform
    geometry = {}
    reader = shapefile.Reader(str(ROOT/'data/slope_units/slope_units_final.shp'))
    for r in reader.iterShapeRecords():
        i = int(r.record['unit_id'])
        if i in restored:
            g = geo_transform(transformer,shape(r.shape.__geo_interface__))
            geometry[i] = (np.array([g.centroid.x,g.centroid.y]),g.area)
    nearest = cKDTree(old_cent).query(np.array([geometry[i][0] for i in restored]))[1]
    folds_new = {int(i):int(old.iloc[j]) for i,j in zip(restored,nearest)}
    fold_values = np.array([int(old.loc[i]) if i in old.index else folds_new[i] for i in ids])
    folds = pd.DataFrame({'unit_id':ids,'fold':fold_values})
    folds.to_csv(out/'spatial5.csv',index=False)
    county = pd.read_csv(ROOT/'features/v2/county_units_v2.csv').set_index('unit_id').county
    cent = np.array([old_geometry[i][0] if i in old_geometry else geometry[i][0] for i in ids])
    area = np.array([old_geometry[i][1] if i in old_geometry else geometry[i][1] for i in ids])
    counties = np.array([str(county.loc[i]) for i in ids])
    counts = pd.read_csv(ROOT/'data/slope_units/slope_units_final_count.csv').set_index('unit_id').reindex(ids)
    pop_dates = pd.DataFrame({'unit_id':ids,'label':y,'study_first_landslide_date':counts.study_first_landslide_date.to_numpy()})

    # Full-population static and temporal sources, never filled from neighbours.
    static = pd.DataFrame({'unit_id':restored})
    for group in ['geometry','terrain','water_network','road','factors_selected']:
        frame = pd.read_csv(ROOT/f'features/v2/groups/{group}.csv').rename(columns={'area_m2':'area'})
        columns = [c for c in STATIC if c in frame]
        assert frame.unit_id.is_unique
        static = static.merge(frame[['unit_id',*columns]],on='unit_id',how='left',validate='one_to_one')
    assert not set(STATIC)-set(static)
    identity = pd.read_csv(ROOT/'features/v2/unit_id_map_v2.csv').set_index('unit_id')
    fixed_ids = identity.loc[restored,'src_fixed_Id'].to_numpy(dtype=int)
    nd = pd.read_csv(ROOT/'features/v2/sources/ndvi_unit_matrix.csv').set_index('unit_id')
    rn = pd.read_csv(ROOT/'features/v2/sources/rain_unit_matrix.csv').set_index('unit_id')
    lu = pd.read_csv(ROOT/'features/v2/groups/landuse.csv').set_index('unit_id')
    assert set(fixed_ids).issubset(nd.index) and set(fixed_ids).issubset(rn.index) and set(restored).issubset(lu.index)
    nd,rn,lu = nd.loc[fixed_ids],rn.loc[fixed_ids],lu.loc[restored]
    years = range(2000,2022)
    arrays = {'ndvi':nd[[f'ndvi_{t}' for t in years]].to_numpy(float),
        **{k:rn[[f'rain_{v}_{t}' for t in years]].to_numpy(float) for k,v in [('maxdaily','maxdaily'),('max30d','max30d'),('heavydays','heavydays'),('cumulative','cumulative')]},
        'monthly':rn[[f'rain_m{m:02d}_{t}' for t in years for m in range(1,13)]].to_numpy(float),
        'crop':lu[[f'lu_cropland_{t}' for t in years]].to_numpy(float),
        'built':lu[[f'lu_builtup_{t}' for t in years]].to_numpy(float)}
    # Recover the exact original pixel-centre support and physical area weights.
    with np.load(args.raw/'unit_bags.npz',allow_pickle=True) as raw:
        use = np.isin(raw['uid'],restored)
        raw_ids,raw_rows = raw['uid'][use],raw['row'][use]
        bands = [str(s) for s in raw['bands']]
        raw_x = raw['X'][use][:,[bands.index(c) for c in ['elevation','slope','aspect']]]
    good = np.isfinite(raw_x).all(axis=1)&(raw_x[:,1]>=0)&(raw_x[:,1]<=90)&(raw_x[:,2]>=0)&(raw_x[:,2]<360)
    raw_ids,raw_rows,raw_x = raw_ids[good],raw_rows[good],raw_x[good]
    radians = np.deg2rad(raw_x[:,2]);nonflat = raw_x[:,1]>0
    terrain = np.column_stack([raw_x[:,:2],np.sin(radians)*nonflat,np.cos(radians)*nonflat]).astype('float32')
    with rasterio.open(args.raw/'unit_id_grid.tif') as grid:
        geod = CRS.from_user_input(grid.crs).get_geod()
        row_areas = {}
        for row in np.unique(raw_rows):
            left,top = grid.transform*(0,int(row));right,bottom = grid.transform*(1,int(row)+1)
            row_areas[int(row)] = abs(geod.polygon_area_perimeter([left,right,right,left],[top,top,bottom,bottom])[0])
    weights = np.array([row_areas[int(r)] for r in raw_rows],dtype='float32')
    with np.load(ROOT/'features/v2/groups/elev_pairs.npz') as z:
        elev_ids,elev_values = z['uid'],z['elev']
    bags = {int(i):(terrain[raw_ids==i],weights[raw_ids==i],elev_values[elev_ids==i]) for i in restored}
    history = WaterHistory(pd.read_csv(ROOT/'features/v3/station_matching/daily_station_observations.csv'),3)
    station = pd.read_csv(ROOT/'features/v3/station_matching/station_assign_v3_full.csv').set_index('unit_id').station
    contexts = {};audits=[]
    restored_index = pd.Index(ids).get_indexer(restored)
    existing_ids = ids[np.isin(ids,old.index)]
    for f in range(5):
        target = out/'spatial'/f'fold{f}';target.mkdir(parents=True)
        refs,_ = assign_reference_dates(pop_dates,folds,'spatial',f)
        old_frame = pd.read_csv(ROOT/f'features/v3/model_inputs/spatial/fold{f}/features84.csv').set_index('unit_id')
        np.testing.assert_array_equal(pd.to_datetime(old_frame.loc[existing_ids,'reference_month']).to_numpy(),pd.to_datetime(refs.set_index('unit_id').loc[existing_ids,'reference_month']).to_numpy())
        temporal = compute(arrays,refs.reference_month.iloc[restored_index])
        fresh = static.copy()
        for j,c in enumerate(NAMES):fresh[c]=temporal[:,j]
        for j,i in enumerate(restored):
            terrain_i,weights_i,elev_i = bags[int(i)]
            water,summary,_ = history.unit(station.loc[i],str(pd.Timestamp(refs.reference_month.iloc[restored_index[j]])),elev_i,terrain_i,weights_i)
            for k,c in enumerate(WATER_COLUMNS):fresh.loc[j,c]=water[k]
            fresh.loc[j,'log1p_valid_pixels']=np.log1p(len(terrain_i))
            fresh.loc[j,'has_valid_pixels']=int(len(terrain_i)>0)
            for k,c in enumerate(SUMMARY_COLUMNS):fresh.loc[j,c]=summary[k]
        fresh = fresh.set_index('unit_id')
        x = pd.concat([old_frame.loc[existing_ids,KEPT],fresh[KEPT]]).reindex(ids).to_numpy(dtype='float32')
        assert x.shape==(25525,81) and not np.isinf(x).any()
        np.testing.assert_array_equal(x[pd.Index(ids).get_indexer(existing_ids)],old_frame.loc[existing_ids,KEPT].to_numpy(dtype='float32'))
        known=np.isfinite(x[:,KEPT.index('preevent_inundation_fraction')])
        np.savez_compressed(target/'features81.npz',unit_id=ids,y=y,x=x,fold=fold_values,area=area,cent=cent,county=counties,reference_month=refs.reference_month.to_numpy(dtype='datetime64[D]'),background_known=known,zone=known&(x[:,KEPT.index('preevent_inundation_fraction')]>0))
        readable=pd.DataFrame(x,columns=KEPT)
        for c in ['reference_month','role','label','unit_id'][::-1]: pass
        readable=pd.concat([refs[['unit_id','label','fold','role','reference_month']],readable],axis=1)
        readable.to_csv(target/'features81.csv',index=False,encoding='utf-8-sig')
        refs.to_csv(target/'reference_dates.csv',index=False,encoding='utf-8-sig')
        contexts[str(f)]=context_plan(ids,y,fold_values,cent,f)
        audits.append({'fold':f,'units':len(ids),'positives':int(y.sum()),'test_units':int((fold_values==f).sum()),'test_positives':int(y[fold_values==f].sum()),'unchanged_rows_verified':len(existing_ids),'restored_units':len(restored),'restored_empty_bags':sum(len(bags[int(i)][0])==0 for i in restored),'restored_all_missing_rows':int(np.isnan(x[restored_index]).all(axis=1).sum())})
        print('BUILT',f,audits[-1],flush=True)
    population.to_csv(out/'population_all.csv',index=False,encoding='utf-8-sig')
    base.to_csv(out/'model_population.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(audits).to_csv(out/'fold_summary.csv',index=False)
    (out/'contexts.json').write_text(json.dumps(contexts,indent=2),encoding='utf-8')
    schema={'version':'new95_spatial81_v1','features':KEPT,'dropped':DROP,'modeled_units':25525,'positive_units':661,'excluded_units':414,'restored_units':restored.tolist(),'new_folds':folds_new,'fold_extension':'nearest existing modeled-unit projected centroid; original fold labels unchanged','water_exclusion':'2010-2021 station minimum, >95% valid DEM pixels below minimum, centroid distance to river <=1000m','missing':'Preserve source NaN; impute and scale using outer-training 4000 context only','context':'train positives retained; 4km near-first; far Bernoulli0.2; cap4000; RandomState42+1000*fold','reference_seed':20261020,'members':8,'ratio':'1:3','source_features':str(ROOT/'features/v3/model_inputs'),'raw_bags_sha256':sha(args.raw/'unit_bags.npz'),'builder_sha256':sha(Path(__file__))}
    (out/'schema.json').write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'complete':True,'ready_for_training':True,'spatial_only':True,'files':{p.relative_to(out).as_posix():sha(p) for p in out.rglob('*') if p.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('PASS five spatial81 views',out,flush=True)


if __name__=='__main__':main()
