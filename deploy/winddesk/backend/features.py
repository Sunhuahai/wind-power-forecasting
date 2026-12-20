"""Construct WindDesk inputs using only observations up to the requested clock."""
from datetime import datetime
import json
import numpy as np
import pandas as pd
from ingest import ROOT, SC, WX, get_calibration
from signals import TURBINES, RATED_KW, mark, to_15min, to_15min_flag

H=pd.Timedelta(hours=1)
Q=pd.Timedelta(minutes=15)
_COEF=None

def _coef():
    global _COEF
    if _COEF is None:
        _COEF=pd.read_csv(ROOT/'bias.csv')
    return _COEF

VARS=['p_norm','ws','rotor_rpm','gen_rpm','pitch_mean','pitch_std','ps_ratio',
      'is_gap','is_negative','is_calm','curt_conf','farm_wide']
def fmt(t):
    return t.strftime('%Y-%m-%d %H:%M')

def weather(db,start,day,asof=None,extended=False,trace=None):
    first=start.floor('h')
    end=(start+(24 if day else 4)*H).ceil('h')
    cutoff=start-(15 if day else 6)*H
    pad=H if extended else 0*H
    rows=pd.read_sql_query('SELECT * FROM wx WHERE valid BETWEEN ? AND ? AND issue BETWEEN ? AND ? ORDER BY issue DESC,valid',
        db,params=(fmt(first-pad),fmt(end+pad),fmt(start-96*H),fmt(cutoff)))
    hours=pd.date_range(first,end,freq='h')
    candidates=[]
    for run,w in rows.groupby('issue',sort=False):
        issue=pd.Timestamp(run)
        if asof and issue>asof:continue
        lead=(start-issue)/H
        if day and (issue>=cutoff or lead>=96):
            continue
        if not day and not 27<lead<=(71 if extended else 51):
            continue
        w.index=pd.to_datetime(w.valid)
        missing=hours.difference(w.index)
        if len(missing)>int(extended):continue
        if len(missing) and not all(missing[0]+offset in w.index for offset in (-H,H)):continue
        candidates.append((len(missing),issue,w,missing))
    if candidates:
        _,issue,w,missing=min(candidates,key=lambda v:v[0])
        if trace is not None:
            trace.update(wxFilled=[fmt(t) for t in missing],lead=(start-issue)/H)
        frame=w[WX].reindex(w.index.union(hours)).interpolate('time',limit_area='inside').loc[hours].copy()
        if day:
            frame['trend']=np.gradient(np.hypot(frame.u100,frame.v100))
        else:
            frame['t2m']-=273.15
            frame['sp']/=100
        grid=pd.date_range(start if day else start+Q,periods=96 if day else 16,freq='15min')
        out=frame.reindex(hours.union(grid)).interpolate('time').loc[grid]
        return issue,out
    if day:
        raise ValueError('前一日 09:00 前没有一批 GFS 完整覆盖目标日 00:00 至次日 00:00 的 25 个整点')
    if extended:raise ValueError('GFS 覆盖不足，须同批连续覆盖，最多插补一个内部整点，时效须大于27且不超过71小时')
    raise ValueError('缺少单批连续覆盖起报至未来 4 小时的 GFS。原模型仅有起始时效大于 27 至 51 小时的有效订正参数')

def day_features(day,issue,w):
    speed=np.hypot(w.u100,w.v100)
    angle=2*np.pi*(w.index.hour+w.index.minute/60)/24
    x=np.column_stack([w[WX],speed,speed**3,w.trend,np.sin(angle),np.cos(angle)])
    return dict(schema='day-input-1',day=str(day.date()),issue=fmt(issue),x=x.astype('float32').tolist())

def history(db,t,unit,grid,trace=None):
    d=pd.read_sql_query('SELECT * FROM obs WHERE unit=? AND stamp BETWEEN ? AND ? ORDER BY stamp',db,
        params=(unit,fmt((grid[0]-Q).floor('10min')),fmt(t)))
    if d.empty:
        raise ValueError(unit+' 没有起报前的 SCADA 数据')
    d.index=pd.to_datetime(d.stamp)
    last=t.floor('10min')
    needed=pd.date_range((t-4*H).floor('10min'),last,freq='10min')
    if trace is not None:
        full=pd.date_range((grid[0]-Q).floor('10min'),last,freq='10min')
        gaps=full.difference(d.index)
        if len(gaps):
            padded=d.reindex(full).ffill(limit=4)
            if padded.loc[needed,'bad'].isna().any():raise ValueError(unit+' 观测缺口超过40分钟或没有可用前值')
            trace['holds'][unit]=[fmt(x) for x in gaps if pd.notna(padded.at[x,'bad'])]
            d=padded
    missing=needed.difference(d.index)
    if len(missing):
        raise ValueError(f'{unit} 最近 4 小时缺 {len(missing)} 条 SCADA，首个缺口为 {fmt(missing[0])}')
    window=d.loc[needed]
    if window[SC].isna().any().any() or window.bad.any():
        raise ValueError(unit+' 近 4 小时有缺测或异常，请检查功率、风速、转速、桨距角和状态字段')
    if last!=t:
        # Only use the last observed value, never the next 10-minute observation.
        d.loc[t,SC]=d.loc[last,SC].values
    out=pd.DataFrame(index=grid)
    for k in SC[:7]:
        out[k]=to_15min(d[k]).reindex(grid)
    for k in SC[7:]:
        out[k]=to_15min_flag(d[k]>0).reindex(grid,fill_value=False)
    rated=RATED_KW[unit]
    pitch=out[['pitch1','pitch2','pitch3']]
    out['is_gap']=out.p_real.isna()|out.ws.isna()
    out['pitch_mean']=pitch.mean(axis=1)
    out['pitch_std']=pitch.std(axis=1)
    out['is_feathered']=pitch.min(axis=1)>75
    out['p_norm']=out.p_real/rated
    out['is_negative']=out.p_real<0
    out['is_calm']=(out.ws<1)&(out.p_real.abs()<.02*rated)
    out['ps_ratio']=out.p_real/out.ws.clip(lower=.5)**3
    return out

def ultra_features(db,t,issue,w,info):
    grid=pd.date_range(end=t-Q,periods=24,freq='15min')
    parts={k:history(db,t,k,grid,info if "holds" in info else None) for k in TURBINES}
    mark(parts,{k:(v,v) for k,v in get_calibration()['curves'].items()})
    def collect(col):
        return pd.concat([d[col] for d in parts.values()],axis=1)
    severe=pd.concat([d.is_gap|d.is_fault|d.is_maint for d in parts.values()],axis=1)
    cluster=pd.DataFrame(dict(p_norm=collect('p_real').sum(axis=1)/sum(RATED_KW.values()),
        ws=collect('ws').mean(axis=1),pitch=collect('pitch_mean').mean(axis=1),
        n=(~collect('is_gap')).sum(axis=1),hard=(collect('curt_conf')>=2).any(axis=1),
        frac=severe.mean(axis=1)))
    history_map={k:d[VARS] for k,d in parts.items()}
    history_map['cluster']=cluster
    lead=(t-issue)/H
    label='28-35' if lead<=35 else '36-43' if lead<=43 else '44-51'
    g=w[WX].to_numpy(np.float32)
    speed=np.hypot(g[:,0],g[:,1])
    direction=np.radians((np.degrees(np.arctan2(-g[:,0],-g[:,1]))+360)%360)
    corr={}
    for k in TURBINES:
        coef=_coef()
        coef=coef[(coef.turbine==k)&(coef.lead_bin==label)]
        row=coef.loc[coef.month==t.month,['a','b']].iloc[0]
        if row.isna().any():
            row=coef[['a','b']].median()
            info['median'].append(k)
        corr[k]=np.clip(float(row.a)*speed.astype(float)+float(row.b),0,None)
    corr['cluster']=np.mean(list(corr.values()),axis=0)
    x={}
    for k,frame in history_map.items():
        h=frame.tail(16).to_numpy(np.float32)
        f=np.column_stack([corr[k],np.sin(direction),np.cos(direction),g[:,2:]])
        a=2*np.pi*t.hour/24
        b=2*np.pi*t.dayofyear/365.25
        scal=[np.sin(a),np.cos(a),np.sin(b),np.cos(b),lead,lead+4,
              h[:,1].mean(),h[:,1].std(),h[:,0].mean(),h[-1,0]-h[0,0]]
        features=np.concatenate([h.ravel(),f.ravel(),scal]).astype(np.float32)
        if not np.isfinite(features).all() or len(features)!=(202 if k=='cluster' else 298):
            raise ValueError(k+' 的特征不完整，未输出')
        x[k]=features.tolist()
    info.update(start=fmt(t-4*H),last=fmt(t.floor('10min')),held=t.minute%10!=0,
                flagged=int(severe.tail(16).sum().sum()),shortContext=bool(collect('is_gap').iloc[:-16].any().any()))
    obj=dict(schema='ultra-input-1',issue=fmt(t),x=x)
    if 'holds' in info:
        obj['met14']=g[:,:2].tolist()
        info['suspects']=[k for k,d in parts.items() if (d.curt_conf.tail(16)>=2).any()]
        info['faults']=[k for k,d in parts.items() if d.is_fault.tail(16).any()]
        info['maintenance']=[k for k,d in parts.items() if d.is_maint.tail(16).any()]
    return obj

def build(db,task,when,asof=None,extended=False):
    if task not in ('ultra','day') or not isinstance(when,str):
        raise ValueError('任务或日期不正确')
    day=task=='day'
    try:
        t=pd.Timestamp(datetime.strptime(when,'%Y-%m-%d' if day else '%Y-%m-%d %H:%M'))
        if t.minute%15 or not 2000<=t.year<=2100:
            raise ValueError
    except ValueError:
        raise ValueError('请按北京时间选择日期，超短期须按 15 分钟对齐') from None
    db.execute('BEGIN')
    try:
        trace=dict(holds={}) if extended else {}
        issue,w=weather(db,t,day,asof,extended,trace if extended else None)
        info=dict(**trace,gfs=fmt(issue),median=[],first=fmt(w.index[0]),end=fmt(w.index[-1]))
        result=day_features(t,issue,w) if day else ultra_features(db,t,issue,w,info)
        return dict(input=result,info=info)
    finally:
        db.rollback()
