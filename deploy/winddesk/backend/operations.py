"""Eligibility preview and newline-delimited task progress."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import runs
from predictor import UNITS

H=timedelta(hours=1)
def suggest(db):
    """Latest covered time per task. Each 4 h/24 h window uses one GFS cycle."""
    now=datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
    latest=[db.execute('SELECT max(stamp) FROM obs WHERE unit=? AND stamp<=?',
               (t,now.strftime('%Y-%m-%d %H:%M'))).fetchone()[0] for t in UNITS]
    bound=datetime.fromisoformat(min(latest)) if all(latest) else None
    options={'ultra':None,'day':None}
    # Iterate consecutive segments of each issue. Never interpolate across gaps.
    def consider(issue,lo,hi):
        if bound and issue+6*H<=bound:
            t=min(bound,hi-4*H,issue+51*H)
            t=t.replace(minute=t.minute//15*15)
            if t>=lo and t>issue+27*H and t>=issue+6*H:
                options['ultra']=max(options['ultra'] or '',t.strftime('%Y-%m-%d %H:%M'))
        day=(hi-24*H).replace(hour=0,minute=0)
        if day>=lo and day-96*H<issue<day-15*H:
            options['day']=max(options['day'] or '',day.strftime('%Y-%m-%d'))
    previous=first=issue=None
    for run,valid in db.execute("SELECT issue,valid FROM wx WHERE issue<=? ORDER BY issue,valid",
                                (now.strftime('%Y-%m-%d %H:%M'),)):
        tick=datetime.fromisoformat(valid)
        if issue!=run or tick-previous!=H:
            if issue:
                consider(datetime.fromisoformat(issue),first,previous)
            issue,first=run,tick
        previous=tick
    if issue:
        consider(datetime.fromisoformat(issue),first,previous)
    return options

def stream(handler,db,params):
    handler.send_response(200)
    handler.send_header('Content-Type','application/x-ndjson; charset=utf-8')
    handler.send_header('Cache-Control','no-store')
    handler.send_header('Connection','close')
    handler.end_headers()
    handler.close_connection=True
    def send(**data):
        handler.wfile.write((json.dumps(data)+'\n').encode())
        handler.wfile.flush()
    def progress(percent,label):
        send(percent=percent,label=label)
    try:
        progress(3,'核对任务与模型版本')
        saved=runs.run(db,params['task'],params['when'],params['hash'],params.get('input_hash'),progress)
        send(percent=100,label='已找到相同批次' if saved['repeat'] else '已保存预测',result=saved)
    except (BrokenPipeError,ConnectionResetError):
        return
    except (ValueError,KeyError,TypeError,sqlite3.Error) as e:
        send(error=str(e)[:230])
    except Exception:
        import traceback
        traceback.print_exc()
        send(error='计算失败，请查看本地服务日志')
