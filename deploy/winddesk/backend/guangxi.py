"""Retrospective wind forecast comparison, Southern region annex 3 (2025)."""
from datetime import datetime,timedelta
import calendar,math,json
from automation import fmt,Q
import runs

def metric(points,cap,threshold):
    errors=[((a-p)/max(a,.2*cap))**2 for a,p in points if a is not None and p is not None]
    score=100*(1-math.sqrt(math.fsum(errors)/len(errors))) if errors else None
    hours=None
    if len(errors)==96:
        hours=max(0,math.ceil(threshold-score-1e-10))*.2*2
    return dict(n=len(errors),score=score,hours=hours,mwh=None if hours is None else hours*cap)

def evaluate(db,params):
    start=datetime.strptime(params['date'],'%Y-%m-%d')
    cap=float(params.get('cap',52.16))
    if not .01<=cap<=100000 or not 2000<=start.year<=2099:raise ValueError('请核对月份及当月装机容量')
    day=str(start.date())
    first=start.replace(day=1)
    count=calendar.monthrange(start.year,start.month)[1]
    end=first+timedelta(days=count)
    forecasts={}
    # Use latest stored version of each issue only once.
    for task,t,body in db.execute("""select task,requested,output from forecasts
        where requested>=? and requested<? order by id""",(fmt(first-16*Q),str(end.date()))):
        forecasts[task,t]=json.loads(body)
    sums={}
    for (task,t),out in forecasts.items():
        if task=='ultra':
            for j,(stamp,v) in enumerate(zip(out['stamps'],out['series']['cluster']),1):
                if stamp==fmt(datetime.fromisoformat(t)+j*Q):
                    sums.setdefault(stamp,[]).append(v)
    marks=params.get('marks',{})
    if not isinstance(marks,dict):raise ValueError('修正格式错误')
    month=[]
    for i in range(count):
        base=first+timedelta(days=i)
        key=str(base.date())
        stamps=[fmt(base+j*Q) for j in range(96)]
        out=forecasts.get(('day',key))
        if key!=day and not out and not any(t in sums for t in stamps):continue
        rows=[]
        for task,threshold in [('day',60),('ultra',65)]:
            actual=runs.observations(db,task,stamps)['cluster']
            items=[]
            for j,t in enumerate(stamps):
                a=actual[j]
                if key==day and t[-5:] in marks:
                    a=marks[t[-5:]]
                    if a is not None and (type(a) not in (float,int) or not 0<=a<=cap*1.1):
                        raise ValueError('可用功率超出范围')
                if task=='ultra':
                    v=sums.get(t,[])
                    p=math.fsum(v)/16 if len(v)==16 else None
                else:p=out['series']['sum'][j] if out else None
                items.append([a,p,len(sums.get(t,[])) if task=='ultra' else int(bool(out))])
            result=metric([(a,p) for a,p,n in items],cap,threshold)
            if key==day:result['points']=items
            rows.append(result)
        month.append(dict(date=key,day=rows[0],ultra=rows[1]))
    hours=sum(r[k]['hours'] or 0 for r in month for k in ('day','ultra'))
    return dict(month=month,count=count,cap=cap,hours=hours,limited=min(10,hours)*cap)

