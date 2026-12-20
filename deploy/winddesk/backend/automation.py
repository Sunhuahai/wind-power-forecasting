"""Single workspace scheduler, serialized with interactive writes."""
from contextlib import closing
from datetime import datetime,timedelta,timezone
import sqlite3,json,logging,threading,time
import ingest,runs

BJ=timezone(timedelta(hours=8))
def now_bj():return datetime.now(BJ).replace(tzinfo=None)
def fmt(t):return t.strftime('%Y-%m-%d %H:%M')
Q=timedelta(minutes=15)

class Worker:
    def __init__(self,path,lock,demo):
        self.path,self.lock,self.demo=path,lock,demo
        self.folder=path.parent/'inbox'
        self.folder.mkdir(exist_ok=True)
        self.stop=threading.Event()
        self.seen={}
        self.lastScan=0
        with closing(sqlite3.connect(path)) as db:self.load(db)

    def load(self,db):
        self.s=dict(enabled=False,fusion=self.demo,ultra=True,day=True,clock='08:30',cursor='2024-10-01 06:00',
                    speed=5,events=[],pending={},last=None,files={},done={},serial=0,alarm='')
        with db:
            db.execute('create table if not exists automation(id integer primary key, state text)')
        row=db.execute('select state from automation where id=1').fetchone()
        if row:
            try:
                state=json.loads(row[0])
                if isinstance(state,dict):self.s.update(state)
            except (ValueError,TypeError):
                logging.exception('Ignoring damaged automation state')
        self.next=0
        self.seen={}
        self.lastScan=0

    def save(self,db):
        with db:db.execute('replace into automation values(1,?)',(json.dumps(self.s,ensure_ascii=False),))

    def status(self):
        s=self.s.copy()
        s.pop('files')
        return dict(**s,folder=str(self.folder),demo=self.demo,now=fmt(now_bj()))

    def log(self,label,error=False):
        self.s['events']=[dict(at=now_bj().strftime('%m-%d %H:%M:%S'),text=label,error=error)]+self.s['events'][:79]
        if error:
            self.s['alarm']=label
            logging.warning(label)

    def control(self,p):
        s=self.s
        if p.get('ack'):s['alarm']=''
        elif p.get('retry'):
            for item in s['pending'].values():item.update(due=0,n=0)
            self.lastScan=0
            for item in s['files'].values():
                if item.get('failed'):item.update(due=0,n=0)
        elif p.get('pause'):s['enabled']=False
        else:
            clock=datetime.strptime(p['clock'],'%H:%M')
            cursor=datetime.strptime(p['cursor'],'%Y-%m-%d %H:%M')
            if cursor.minute%15 or not 2000<=cursor.year<=2099 or p['speed'] not in (2,5,15,60):
                raise ValueError('起点须按15分钟对齐，请核对速度和年份')
            if clock.hour>=9:raise ValueError('日前任务请设在北京时间 09:00 前')
            if self.demo and not '2023-12-08 00:00'<=fmt(cursor)<='2024-12-13 19:00':
                raise ValueError('请输入历史示例覆盖范围内的时间')
            if self.demo and fmt(cursor)!=s['cursor']:
                s.update(done={},pending={},last=None)
            if s.get('fusion')!=bool(p.get('fusion',False)):s.update(done={},pending={})
            s.update(fusion=p.get('fusion') is True,enabled=True,clock=clock.strftime('%H:%M'),cursor=fmt(cursor),speed=p['speed'],
                     day=p['day'] is True,ultra=p['ultra'] is True)
            self.next=self.lastScan=0
            self.log('已启动历史模拟' if self.demo else '已启动目录监测')
        with closing(sqlite3.connect(self.path)) as db:self.save(db)
        return self.status()

    def scan(self,db,ts):
        changed=False
        self.folder.mkdir(exist_ok=True)
        for file in self.folder.iterdir():
            if file.suffix.lower()!='.csv' or file.is_symlink() or not file.is_file():continue
            key=file.name
            stat=file.stat()
            sig=str((stat.st_size,stat.st_mtime_ns))
            old=self.s['files'].get(key,{})
            if self.seen.get(key)!=sig:
                self.seen[key]=sig
                continue
            if old.get('sig')==sig:
                if not old.get('failed') or old['due']>ts:continue
            else:old={}
            try:
                if stat.st_size>128*1024**2:raise ValueError('超过 128 MiB')
                raw=file.read_bytes()
                if file.stat().st_mtime_ns!=stat.st_mtime_ns:continue
                result=ingest.ingest(db,raw)
                self.s['files'][key]=dict(sig=sig)
                self.log(f"{key} · 新增 {result['added']} 行 · 异常 {result['bad']} · 缺口 {result['gaps']}",bool(result['bad'] or result['gaps']))
                if result['added']:
                    for job in self.s['pending'].values():job['due']=0
                    self.s['serial']+=1
            except Exception as e:
                n=old.get('n',0)+1
                delay=min(300,10*2**min(n,5))
                self.s['files'][key]=dict(sig=sig,failed=True,n=n,due=ts+delay)
                self.log(f'{key} · {e} · {delay} 秒后重试',True)
            changed=True
            if self.stop.is_set():break
        return changed

    def tick(self,db,now,ts):
        s=self.s
        if not s['enabled']:return
        changed=False
        if not self.demo and ts>=self.lastScan+5:
            self.lastScan=ts
            changed=self.scan(db,ts)
        clock=datetime.fromisoformat(s['cursor']) if self.demo else now
        if self.demo and fmt(clock)>'2024-12-13 19:00':
            s.update(enabled=False,cursor='2024-12-13 19:00')
            self.log('历史回放已到末尾')
            self.save(db)
            return
        if not self.demo or ts>=self.next:
            slot=clock.replace(minute=clock.minute//15*15,second=0,microsecond=0)
            tasks={'ultra':fmt(slot)}
            if slot.strftime('%H:%M')>=s['clock'] or (not self.demo and clock.strftime('%H:%M')>=s['clock']):
                tasks['day']=str((slot+timedelta(days=1)).date())
            for kind,target in tasks.items():
                if not s[kind] or s['done'].get(kind)==target:continue
                old=s['pending'].get(kind)
                if old and old['when']==target:continue
                if old:self.log(kind+' '+old['when']+' 超出重试窗口，已切换新任务',True)
                s['pending'][kind]=dict(when=target,n=0,due=0)
                changed=True
            if self.demo:
                s['cursor']=fmt(slot+Q)
                self.next=ts+s['speed']
                changed=True
        for kind,job in list(s['pending'].items()):
            if not s[kind] or ts<job['due']:continue
            target=job['when']
            if kind=='day' and target<=str(clock.date()) and not self.demo:
                del s['pending'][kind]
                self.log('日前 '+target+' 已过期',True)
                changed=True
                continue
            try:
                key=db.execute('select hash from defaults where task=?',(kind,)).fetchone()[0]
                if s.get('fusion'):
                    key=db.execute('select hash from packages where task=? and version=? and builtin=1',(kind,'GX-'+kind+'-R4')).fetchone()[0]
                result=runs.run(db,kind,target,key,asof=clock)
                s['done'][kind]=target
                del s['pending'][kind]
                s['serial']+=1
                s['last']=dict(id=result['id'],kind=kind,when=target,clock=fmt(clock))
                self.log(('R4 · ' if s.get('fusion') else '')+('日前 ' if kind=='day' else '超短期 ')+target+' · #'+str(result['id'])+(' 复用' if result['repeat'] else ' 已保存'))
            except Exception as e:
                job['n']+=1
                delay=1 if self.demo else min(300,15*2**min(job['n']-1,5))
                job['due']=ts+delay
                if self.demo and job['n']==1:self.next=max(self.next,ts+2.5)
                self.log(target+' · '+str(e)[:170]+f' · {delay} 秒后重试',True)
            changed=True
        if changed:self.save(db)

    def _record_error(self, exc):
        logging.exception('scheduler')
        with self.lock:
            self.log('调度异常，10 秒后重试 · '+str(exc),True)
            with closing(sqlite3.connect(self.path,timeout=20)) as db:
                self.save(db)

    def loop(self):
        while not self.stop.wait(1):
            try:
                with self.lock:
                    if self.stop.is_set() or not self.s['enabled']:continue
                    with closing(sqlite3.connect(self.path,timeout=20)) as db:self.tick(db,now_bj(),time.time())
            except Exception as e:
                try:self._record_error(e)
                except Exception:logging.exception('scheduler state save failed')
                self.stop.wait(10)
