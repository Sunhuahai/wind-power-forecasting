"""Normalise one local CSV per transaction. All times are Beijing civil time."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import numpy as np
import pandas as pd
from signals import RATED_KW

ROOT=Path(__file__).resolve().parent
CAL=None

def get_calibration():
    global CAL
    if CAL is None:
        CAL=json.loads((ROOT/'calibration.json').read_text(encoding='utf8'))
    return CAL
FIELDS={'统计时间':'stamp','设备名称':'unit','型号名称':'model','平均网侧有功功率(kW)':'p_real',
        '平均风速(m/s)':'ws','平均叶轮转速瞬时值(rpm)':'rotor_rpm','平均发电机转速瞬时值(rpm)':'gen_rpm',
        **{f'平均{k}#变桨桨距角(deg)':f'pitch{k}' for k in (1,2,3)},
        '风机正常运行时间(h)':'is_running','风机故障时间(h)':'is_fault','风机维护时间(h)':'is_maint'}
SC=list(FIELDS.values())[3:]
WX=['u100','v100','t2m','sp','rh']
GF=['issue_time_bj','valid_time_bj','lead_hour',*WX]

def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS obs(unit TEXT,stamp TEXT,p_real REAL,ws REAL,rotor_rpm REAL,gen_rpm REAL,
      pitch1 REAL,pitch2 REAL,pitch3 REAL,is_running REAL,is_fault REAL,is_maint REAL,bad INTEGER,
      PRIMARY KEY(unit,stamp)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS wx(issue TEXT,valid TEXT,u100 REAL,v100 REAL,t2m REAL,sp REAL,rh REAL,
      PRIMARY KEY(issue,valid)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS intake(digest TEXT PRIMARY KEY, report TEXT);
    """)

def inventory(db):
    rows=db.execute('SELECT unit,count(*),min(stamp),max(stamp),sum(bad) FROM obs GROUP BY unit ORDER BY unit').fetchall()
    met=db.execute('SELECT count(*),count(distinct issue),min(valid),max(valid) FROM wx').fetchone()
    return dict(units=rows,gfs=met,files=db.execute('SELECT count(*) FROM intake').fetchone()[0])

def parse_csv(raw):
    if not raw or b'\x00' in raw:
        raise ValueError('需要 UTF-8 或 GB18030 编码的非空 CSV')
    try:
        raw.decode('utf-8-sig')
        enc='utf-8-sig'
    except UnicodeDecodeError:
        enc='gb18030'
    header=pd.read_csv(BytesIO(raw),encoding=enc,nrows=0).columns
    weather='issue_time_bj' in header or 'valid_time_bj' in header
    required=GF if weather else [k for k,v in FIELDS.items() if v!='rotor_rpm']
    missing=set(required)-set(header)
    if missing:
        raise ValueError('缺少字段 '+'、'.join(sorted(missing)))
    cols=GF if weather else [k for k in FIELDS if k in header]
    data=pd.read_csv(BytesIO(raw),encoding=enc,usecols=cols,low_memory=False,na_values=['--'])
    if data.empty:
        raise ValueError('没有数据行')
    return data.rename(columns=FIELDS),weather

def clock(s,step):
    v=pd.to_datetime(s,errors='coerce',format='mixed')
    if not isinstance(v.dtype,pd.DatetimeTZDtype) and not pd.api.types.is_datetime64_any_dtype(v):
        raise ValueError(f'{s.name} 须为北京时间，按 {step} 分钟对齐，不能缺失')
    if getattr(v.dt,'tz',None) is not None or v.isna().any() or (v!=v.dt.floor(f'{step}min')).any():
        raise ValueError(f'{s.name} 须为北京时间，按 {step} 分钟对齐，不能缺失')
    return v

def numbers(data,keys):
    for k in keys:
        data[k]=pd.to_numeric(data[k],errors='coerce').replace([np.inf,-np.inf],np.nan)

def normalise(raw):
    d,weather=parse_csv(raw)
    report=dict(rows=len(d),rotor=False)
    if weather:
        keys=['issue_time_bj','valid_time_bj']
        for k in keys:
            d[k]=clock(d[k],60)
        numbers(d,['lead_hour',*WX])
        if not (((d[keys[1]]-d[keys[0]]).dt.total_seconds()==d.lead_hour*3600)&(d.lead_hour>=0)).all():
            raise ValueError('GFS 起报、有效时刻与 lead_hour 不一致')
        if not (d.t2m.between(180,350)&d.sp.between(30000,110000)&d.rh.between(0,100)
                &d.u100.abs().le(150)&d.v100.abs().le(150)).all():
            raise ValueError('GFS 缺测或数值越界，请核对温度 K、气压 Pa、湿度 % 和风分量 m/s')
        report.update(source='GFS',bad=0,negative=0,cycles=int(d[keys[0]].nunique()))
        cols=keys+WX
    else:
        keys=['unit','stamp']
        d['stamp']=clock(d.stamp,10)
        if not d.unit.isin(RATED_KW).all():
            raise ValueError('设备名称与十机风电场 10 台机组不匹配')
        rated=d.unit.map(RATED_KW)
        if not d.model.eq('GW191/'+rated.astype(int).astype(str)).fillna(False).all():
            raise ValueError('机组型号与额定容量不符')
        if 'rotor_rpm' not in d:
            d['rotor_rpm']=np.nan
        numbers(d,SC)
        mask=d.rotor_rpm.isna()&d.unit.eq('F11')
        if mask.any():
            d.loc[mask,'rotor_rpm']=d.loc[mask,'gen_rpm']/get_calibration()['ratio']
            report['rotor']=True
        if d.groupby('unit')[SC].count().eq(0).any().any():
            raise ValueError('存在全空的必需测点，请检查字段或叶轮转速')
        # Flag questionable readings. Negative station consumption is preserved.
        bad=(~d.p_real.between(-200,rated*1.05)|~d.ws.between(0,40)|
             ((d.ws<=1)&(d.p_real>rated*.15))|~d.gen_rpm.between(0,2500)|
             ~d.rotor_rpm.between(0,300)|d[SC].isna().any(axis=1))
        d['bad']=bad.astype(int)
        report.update(source=', '.join(sorted(d.unit.unique())),bad=int(bad.sum()),negative=int((d.p_real<0).sum()))
        cols=keys+SC+['bad']
    for k in (keys if weather else ['stamp']):
        d[k]=d[k].dt.strftime('%Y-%m-%d %H:%M')
    d=d[cols].drop_duplicates()
    if d.duplicated(keys).any():
        raise ValueError('文件内同一时刻存在冲突记录，请先核实来源')
    d=d.sort_values(keys)
    group=d.groupby(keys[0])[keys[1]]
    gaps=(pd.to_datetime(group.max())-pd.to_datetime(group.min())).dt.total_seconds()/(3600 if weather else 600)+1-group.size()
    report.update(start=d[keys[1]].min(),end=d[keys[1]].max(),gaps=int(gaps.sum()),duplicates=report['rows']-len(d))
    return 'wx' if weather else 'obs',d,report

def ingest(db,raw):
    digest=hashlib.sha256(raw).hexdigest()
    existing=db.execute('SELECT report FROM intake WHERE digest=?',(digest,)).fetchone()
    if existing:
        return dict(json.loads(existing[0]),repeat=True,added=0)
    table,frame,report=normalise(raw)
    with db:
        db.execute('BEGIN IMMEDIATE')
        # Compare overlapping keys inside this transaction. Preserve the old rows on conflict.
        db.execute(f'CREATE TEMP TABLE incoming AS SELECT * FROM {table} WHERE 0')
        try:
            rows=frame.astype(object).where(frame.notna(),None).itertuples(index=False,name=None)
            db.executemany('INSERT INTO incoming VALUES ('+','.join(['?']*len(frame.columns))+')',rows)
            cols=[r[1] for r in db.execute(f'PRAGMA table_info({table})')]
            on=' AND '.join(f'a.{k}=b.{k}' for k in cols[:2])
            diff=' OR '.join(f'a.{k} IS NOT b.{k}' for k in cols[2:])
            if db.execute(f'SELECT 1 FROM incoming a JOIN {table} b ON {on} WHERE {diff} LIMIT 1').fetchone():
                raise ValueError('与库中相同时间的记录冲突，已取消本文件导入，原记录未更改')
            report['added']=db.execute(f'INSERT OR IGNORE INTO {table} SELECT * FROM incoming').rowcount
            db.execute('INSERT OR IGNORE INTO intake VALUES(?,?)',(digest,json.dumps(report)))
        finally:
            db.execute('DROP TABLE incoming')
    return report
