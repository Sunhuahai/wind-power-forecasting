"""Versioned packages and immutable forecasts in the local workspace."""
from datetime import datetime, timezone, timedelta
from collections import OrderedDict
import hashlib
import json
import math
import threading

import pandas as pd
import features
from signals import to_15min
from predictor import ROOT, Model, VERSIONS, UNITS, canonical, digest, manifest, require

PACKAGE_DELTA_FORMAT = 'winddesk-package-delta-1'
_MODEL_CACHE: OrderedDict = OrderedDict()
_MODEL_LOCK = threading.RLock()
_MAX_MODELS = 4


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS packages(
      hash TEXT PRIMARY KEY,task TEXT NOT NULL,version TEXT NOT NULL,builtin INTEGER NOT NULL,
      body BLOB NOT NULL, UNIQUE(task,version));
    CREATE TABLE IF NOT EXISTS defaults(task TEXT PRIMARY KEY,hash TEXT NOT NULL REFERENCES packages);
    CREATE TABLE IF NOT EXISTS forecasts(
      id INTEGER PRIMARY KEY,task TEXT NOT NULL,requested TEXT NOT NULL,created TEXT NOT NULL,
      model_hash TEXT NOT NULL REFERENCES packages,input_hash TEXT NOT NULL,gfs TEXT NOT NULL,
      snapshot BLOB NOT NULL,output BLOB NOT NULL,UNIQUE(model_hash,input_hash));
    """)
    for task,version in VERSIONS.items():
        existing = db.execute('SELECT hash FROM packages WHERE task=? AND version=?', (task, version)).fetchone()
        if not existing:
            register(db, json.loads((ROOT/'models'/f'{task}.wdmodel').read_bytes()), True)
            existing = (db.execute('SELECT hash FROM packages WHERE task=? AND version=?', (task, version)).fetchone())
        base_hash = existing[0]
        for suffix,rev in (('15','R5'),('14','R4')):
            name = 'GX-'+task+'-'+rev
            if db.execute('SELECT 1 FROM packages WHERE task=? AND version=? AND builtin=1',
                          (task, name)).fetchone():
                continue
            pack = json.loads((ROOT/'models'/f'{task}{suffix}.wdmodel').read_bytes())
            if isinstance(pack, dict) and pack.get('format') == 'winddesk-model-delta-1':
                body = _delta_body(pack, task, rev, base_hash)
                _store(db, pack['sha256'], task, name, True, body)
            else:
                register(db, pack, True)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_fusion(task, fusion):
    ultra = task == 'ultra'
    require(isinstance(fusion, dict), '模型结构或节点不符合规范')
    if 'r5' in fusion:
        require(set(fusion) == {'r5'}, '模型清单与任务、场站或特征协议不符')
        value = fusion['r5']
        require(type(value) is list and len(value) == (3 if ultra else 2)
                and all(_number(v) and abs(v) <= 1.5 for v in value), '模型结构或节点不符合规范')
        return
    require(set(fusion) == {'bias','curve','weights'}, '模型结构或节点不符合规范')
    for name, size in (('bias',4), ('curve',21), ('weights',3)):
        value = fusion.get(name)
        require(type(value) is list and len(value) == size
                and all(_number(v) and abs(v) < 100 for v in value), '模型结构或节点不符合规范')
    require(all(0 <= v <= 1.5 for v in fusion['weights']), '模型结构或节点不符合规范')


def _delta_body(pack, task, rev, base_hash):
    """Validate a compact on-disk delta that shares base weights losslessly."""
    require(set(pack) == {'format','base','manifest','models','sha256'}, '模型增量包格式错误')
    require(pack['format'] == 'winddesk-model-delta-1', '模型增量包格式错误')
    require(pack['base'] == f'{task}.wdmodel', '模型增量包基础版本不匹配')
    version = 'GX-'+task+'-'+rev
    require(pack['manifest'] == manifest(task, version), '模型清单与任务、场站或特征协议不符')
    require(isinstance(pack['models'], dict) and set(pack['models']) == {'fusion'}, '模型增量包只能追加融合参数')
    _check_fusion(task, pack['models']['fusion'])
    key = pack['sha256']
    require(isinstance(key, str) and len(key) == 64
            and all(c in '0123456789abcdef' for c in key), '模型校验值格式错误')
    require(isinstance(base_hash, str) and len(base_hash) == 64, '基础模型摘要异常')
    return canonical(dict(format=PACKAGE_DELTA_FORMAT, base=base_hash, manifest=pack['manifest'],
                          models=pack['models'], sha256=key))


def _store(db, key, task, version, builtin, body):
    with db:
        db.execute('BEGIN IMMEDIATE')
        previous = db.execute('SELECT hash FROM packages WHERE task=? AND version=?',
                              (task, version)).fetchone()
        require(not previous or previous[0] == key, '相同任务和版本号已对应其他权重，请使用新版本号')
        if not previous:
            db.execute('INSERT INTO packages VALUES (?,?,?,?,?)',
                       (key, task, version, 1 if builtin else 0, body))
        if builtin:
            db.execute('INSERT OR IGNORE INTO defaults VALUES(?,?)', (task, key))
    return bool(previous)


def register(db, pack, builtin=False):
    engine = Model(pack)
    m = engine.meta
    repeat = _store(db, engine.key, m['task'], m['version'], builtin, canonical(pack))
    return dict(hash=engine.key, version=m['version'], repeat=repeat)


def catalogue(db):
    records=db.execute("""SELECT p.task,p.version,p.hash,p.builtin,p.hash=d.hash FROM packages p
        JOIN defaults d ON p.task=d.task ORDER BY p.task,p.rowid DESC""")
    return [dict(task=t,version=v,hash=h,builtin=bool(b),active=bool(a)) for t,v,h,b,a in records]


def _read_pack(db, key, depth=0):
    require(isinstance(key,str),'请选择模型版本')
    row=db.execute('SELECT body FROM packages WHERE hash=?',(key,)).fetchone()
    require(row,'未登记的模型版本')
    obj=json.loads(row[0])
    require(isinstance(obj,dict),'登记摘要异常')
    if obj.get('format') == PACKAGE_DELTA_FORMAT:
        require(depth < 2 and set(obj) == {'format','base','manifest','models','sha256'}, '登记摘要异常')
        base = _read_pack(db, obj['base'], depth + 1)
        require(isinstance(base.get('models'), dict) and isinstance(obj['models'], dict)
                and set(obj['models']).isdisjoint(base['models']), '登记摘要异常')
        models = dict(base['models'])
        models.update(obj['models'])
        pack = dict(manifest=obj['manifest'], models=models, sha256=obj['sha256'])
        require(pack['sha256'] == digest(dict(manifest=pack['manifest'], models=pack['models'])),
                '登记摘要异常')
        return pack
    require(obj.get('sha256') == key, '登记摘要异常')
    return obj


def read_pack(db,key):
    return _read_pack(db,key)


def _raw_body(db, key):
    require(isinstance(key,str),'请选择模型版本')
    row=db.execute('SELECT body FROM packages WHERE hash=?',(key,)).fetchone()
    require(row,'未登记的模型版本')
    return row[0].encode('utf-8') if isinstance(row[0], str) else bytes(row[0])


def load_model(db, key):
    """Return a validated Model, caching immutable packages by content."""
    require(isinstance(key,str),'请选择模型版本')
    raw = _raw_body(db, key)
    token = (key, hashlib.sha256(raw).digest())
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(token)
        if cached is not None:
            _MODEL_CACHE.move_to_end(token)
            return cached
    obj = json.loads(raw)
    if isinstance(obj, dict) and obj.get('format') == PACKAGE_DELTA_FORMAT:
        obj = _read_pack(db, key)
    require(isinstance(obj, dict) and obj.get('sha256') == key, '登记摘要异常')
    model = Model(obj)
    with _MODEL_LOCK:
        _MODEL_CACHE[token] = model
        while len(_MODEL_CACHE) > _MAX_MODELS:
            _MODEL_CACHE.popitem(last=False)
    return model


def activate(db,key):
    model=load_model(db,key)
    with db:
        db.execute('UPDATE defaults SET hash=? WHERE task=?',(key,model.meta['task']))
    return catalogue(db)


def history(db):
    rows=db.execute("""SELECT f.id,f.task,f.requested,f.created,p.version,f.gfs,f.model_hash
        FROM forecasts f JOIN packages p ON p.hash=f.model_hash ORDER BY f.id DESC""")
    return [dict(id=i,task=t,when=w,created=c,version=v,gfs=g,model_hash=h) for i,t,w,c,v,g,h in rows]


def features_for(db, task, when, key=None, **kwargs):
    extended = False
    if key not in (None, ''):
        model = load_model(db, key)
        require(model.meta['task'] == task, '所选模型不适用于此任务')
        extended = bool(model.mix)
    return features.build(db, task, when, extended=extended, **kwargs)


def run(db,task,when,key,expected=None,progress=lambda *args:None,asof=None):
    model=load_model(db,key)
    require(model.meta['task']==task,'所选模型不适用于此任务')
    progress(22,"模型校验完成，正在对齐气象与历史数据")
    snapshot=features.build(db,task,when,asof,extended=bool(model.mix))
    obj=snapshot['input']
    progress(48,"输入就绪，开始计算功率")
    output=model.run(obj,progress)
    if expected is not None:
        require(expected==output['input_hash'],'输入已发生变化，请重新生成特征')
    progress(94,"汇总单机结果并写入数据库")
    now=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
    with db:
        cur=db.execute("""INSERT INTO forecasts(task,requested,created,model_hash,input_hash,gfs,snapshot,output)
        VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(model_hash,input_hash) DO NOTHING""",
            (task,when,now,key,output['input_hash'],snapshot['info']['gfs'],canonical(snapshot),canonical(output)))
        i=db.execute('SELECT id FROM forecasts WHERE model_hash=? AND input_hash=?',
                     (key,output['input_hash'])).fetchone()[0]
    return dict(id=i,repeat=cur.rowcount==0)


def observations(db,task,stamps):
    # Join actuals only when reading a completed forecast. Never feed these to inference.
    index=pd.DatetimeIndex(stamps)
    start=index[0].floor('10min')
    stop=(index[-1]+features.Q).ceil('10min')
    result={}
    for k in UNITS:
        rows=db.execute("""SELECT stamp,p_real FROM obs WHERE unit=? AND stamp BETWEEN ? AND ?
            AND (bad IS NULL OR bad=0) ORDER BY stamp""",
                        (k,features.fmt(start),features.fmt(stop))).fetchall()
        values=[None]*len(stamps)
        if len(rows)>1:
            s=pd.Series([r[1] for r in rows],index=pd.to_datetime([r[0] for r in rows]),dtype=float)
            grid=s.reindex(pd.date_range(start,stop,freq='10min'))
            if task=='day':
                means=grid.resample('5min').ffill().resample('15min').sum(min_count=3)/3
            else:
                means=to_15min(grid)
                # Do not bridge absent observation endpoints.
                for ts in index:
                    if grid.loc[ts.floor('10min'):(ts+features.Q).ceil('10min')].isna().any():
                        means.loc[ts]=float('nan')
            values=[None if pd.isna(y) else y/1000 for y in means.reindex(index)]
        result[k]=values
    result['cluster']=[None if None in row else sum(row) for row in zip(*result.values())]
    return result


def get(db,ident):
    require(type(ident) is int and ident>0,'批次编号错误')
    row=db.execute('SELECT task,requested,created,snapshot,output FROM forecasts WHERE id=?',(ident,)).fetchone()
    require(row,'未找到该预测批次')
    task,when,created,snapshot,output=row
    out=json.loads(output)
    return dict(id=ident,task=task,when=when,created=created,**json.loads(snapshot),**out,
                actuals=observations(db,task,out['stamps']))


def dispatch(db,path,obj):
    require(isinstance(obj,dict),'请求格式错误')
    if path=='/api/register':
        return register(db,obj)
    if path=='/api/activate':
        return activate(db,obj['hash'])
    if path=='/api/package':
        return read_pack(db,obj['hash'])
    if path=='/api/run':
        return run(db,obj['task'],obj['when'],obj['hash'],obj.get('input_hash'))
    if path=='/api/snapshot':
        return get(db,obj['id'])['input']
    if path=='/api/result':
        return get(db,obj['id'])
    raise ValueError('未识别的请求')
