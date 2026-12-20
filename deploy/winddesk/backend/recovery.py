"""Per-user SQLite snapshots. Never restore arbitrary client paths."""
from contextlib import closing
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import logging
import uuid

PATTERN=re.compile(r'(\d{8}-\d{12})-(auto|manual|before|exit)-([0-9a-f]{64})\.sqlite3')
TABLES={'obs','wx','intake','packages','defaults','forecasts','settings','turbines'}

def check(db):
    db.execute('PRAGMA trusted_schema=OFF')
    if db.execute('PRAGMA quick_check').fetchone()!=('ok',):
        raise ValueError('数据库完整性检查失败')
    tables={r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not TABLES <= tables or db.execute("SELECT 1 FROM sqlite_master WHERE type='trigger'").fetchone():
        raise ValueError('工作区结构不兼容')
    if db.execute('PRAGMA foreign_key_check').fetchone():
        raise ValueError('模型引用异常')
    prefs=db.execute('SELECT prefs FROM settings WHERE id=1').fetchone()
    if not prefs or not isinstance(json.loads(prefs[0]),dict):
        raise ValueError('设置异常')
    tasks={r[0] for r in db.execute('SELECT d.task FROM defaults d JOIN packages p ON p.hash=d.hash AND d.task=p.task')}
    if tasks!={'ultra','day'}:
        raise ValueError('默认模型不完整')

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

class Safety:
    def __init__(self,path):
        self.path=path
        self.folder=path.parent/'backups'
        self.marker=path.parent/'running'
        self.notice=[]
        self.folder.mkdir(parents=True,exist_ok=True)

    def catalogue(self):
        items=[]
        for p in sorted(self.folder.glob('*.sqlite3'),reverse=True):
            m=PATTERN.fullmatch(p.name)
            if m and p.is_file() and not p.is_symlink():
                items.append(dict(id=p.name,kind=m[2],time=datetime.strptime(m[1],'%Y%m%d-%H%M%S%f').strftime('%Y-%m-%d %H:%M:%S'),size=p.stat().st_size))
        return items

    def save(self,db,kind):
        stamp=datetime.now().strftime('%Y%m%d-%H%M%S%f')
        temp=self.folder/(stamp+'.part')
        temp.unlink(missing_ok=True)
        try:
            with closing(sqlite3.connect(temp)) as dst:
                db.backup(dst)
                check(dst)
            name=f'{stamp}-{kind}-{sha(temp)}.sqlite3'
            temp.rename(self.folder/name)
            logging.info('snapshot %s',name)
            return name
        finally:
            temp.unlink(missing_ok=True)

    def verified(self,name):
        m=PATTERN.fullmatch(name)
        p=self.folder/name
        if not m or not p.is_file() or p.is_symlink() or sha(p)!=m[3]:
            raise ValueError('找不到备份或 SHA-256 校验失败')
        with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as src:
            check(src)
        return p

    def restore(self,db,name):
        p=self.verified(name)
        with closing(sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)) as src:
            before=self.save(db,'before')
            src.backup(db)
            try:
                check(db)
            except Exception:
                with closing(sqlite3.connect(self.verified(before).as_uri()+'?mode=ro',uri=True)) as rollback:
                    rollback.backup(db)
                raise
        self.notice=['已恢复 '+name[:15]+'，还原前的工作区已另存。']
        logging.warning('restored %s previous %s',name,before)
        return before

    def begin(self):
        import msvcrt
        lock=(self.path.parent/'instance.lock').open('a+b')
        self.lock=lock
        try:
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:
                raise RuntimeError('工作区已被占用，请使用已启动的窗口。') from e
            prior_marker=self.marker.exists()
            if self.path.exists():
                try:
                    with closing(sqlite3.connect(self.path)) as db:
                        check(db)
                    if prior_marker:
                        self.notice.append('上次未正常退出。请核对最后一批导入和预测记录，缺失时重新执行。')
                    self.marker.write_text(str(os.getpid()))
                    return
                except (ValueError,sqlite3.DatabaseError) as exc:
                    if isinstance(exc,sqlite3.DatabaseError) and getattr(exc,'sqlite_errorcode',None) not in (11,26):
                        raise
                    logging.exception('Workspace check failed')
                    if isinstance(exc,ValueError) and self.path.stat().st_size and str(exc)!='数据库完整性检查失败':
                        raise
            elif not self.catalogue():
                if prior_marker:
                    self.notice.append('上次未正常退出。请核对最后一批导入和预测记录，缺失时重新执行。')
                self.marker.write_text(str(os.getpid()))
                return
            for entry in self.catalogue():
                try:
                    src=self.verified(entry['id'])
                    break
                except (ValueError,sqlite3.Error,OSError):
                    logging.exception('Skipping invalid snapshot')
            else:
                raise RuntimeError('没有可用备份，已停止启动并保留原库。请查阅用户操作手册。')
            import shutil
            quarantine=self.path.parent/'recovery'/uuid.uuid4().hex
            quarantine.mkdir(parents=True)
            temp=quarantine/'candidate'
            shutil.copyfile(src,temp)
            if sha(temp)!=sha(src):
                raise OSError('恢复副本校验失败')
            for suffix in ('-journal','-wal','-shm',''):
                p=Path(str(self.path)+suffix)
                if p.exists():
                    p.rename(quarantine/p.name)
            temp.rename(self.path)
            if prior_marker:
                self.notice.append('上次未正常退出。请核对最后一批导入和预测记录，缺失时重新执行。')
            self.notice.append('原库缺失或损坏，已从 '+entry['time']+' 自动恢复。请核对备份之后的数据。')
            self.marker.write_text(str(os.getpid()))
            logging.warning('Recovered %s quarantine %s',src,quarantine)
        except BaseException:
            try:
                if getattr(self,'lock',None) is lock:
                    lock.close()
            except OSError:
                pass
            raise

    def auto(self,kind):
        try:
            if kind=='auto' and any(x['id'].startswith(datetime.now().strftime('%Y%m%d')) for x in self.catalogue()):
                return
            with closing(sqlite3.connect(self.path)) as db:
                self.save(db,kind)
        except Exception:
            logging.exception('Backup failed')
            self.notice.append('自动备份失败，请检查磁盘空间和写入权限。')
            print(self.notice[-1],flush=True)

    def finish(self):
        self.marker.unlink(missing_ok=True)
        self.lock.close()
