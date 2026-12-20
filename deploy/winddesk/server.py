"""WindDesk localhost launcher. CSV pipeline with pandas and NumPy."""
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sqlite3
import time
import webbrowser
import threading
import logging
from recovery import Safety
import automation,guangxi
import ingest
import features
import runs
import operations
import reports
from atlas import winddesk_extension
from predictor import digest

UPLOAD = threading.RLock()
MAX_INFLIGHT_UPLOAD_BYTES = 160 * 1024**2
UPLOAD_BUDGET_LOCK = threading.Lock()
INFLIGHT_UPLOAD_BYTES = 0
UPLOAD_READ_CHUNK = 1024 * 1024
SAFETY = None


@contextmanager
def reserve_upload_budget(size):
    """Bound aggregate in-flight request bytes across concurrent uploads."""
    global INFLIGHT_UPLOAD_BYTES
    with UPLOAD_BUDGET_LOCK:
        if size > MAX_INFLIGHT_UPLOAD_BYTES or INFLIGHT_UPLOAD_BYTES + size > MAX_INFLIGHT_UPLOAD_BYTES:
            raise BufferError('当前并发上传已达内存上限，请稍后重试')
        INFLIGHT_UPLOAD_BYTES += size
    try:
        yield
    finally:
        with UPLOAD_BUDGET_LOCK:
            INFLIGHT_UPLOAD_BYTES = max(0, INFLIGHT_UPLOAD_BYTES - size)


def read_bounded_body(stream, size, max_size, deadline_seconds=90):
    """Read an exact Content-Length body in chunks without holding global DB locks."""
    if not 0 < size <= max_size:
        raise ValueError('空文件或大小超限')
    buf = bytearray()
    remaining = size
    deadline = time.monotonic() + deadline_seconds
    while remaining > 0:
        if time.monotonic() > deadline:
            raise TimeoutError('上传超时，请重试')
        chunk = stream.read(min(remaining, UPLOAD_READ_CHUNK))
        if not chunk:
            raise ValueError('文件传输不完整')
        buf.extend(chunk)
        remaining -= len(chunk)
    return bytes(buf)

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
DB = Path(os.environ.get('LOCALAPPDATA', str(ROOT))) / 'WindDesk-Atlas' / 'workspace.sqlite3'
ASSETS = {p.name: p for p in WEB.iterdir() if p.suffix in {'.html', '.js', '.css', '.svg'}}
STATIC_MIME = {'.html':'text/html','.css':'text/css','.js':'text/javascript','.svg':'image/svg+xml',
               '.f32':'application/octet-stream'}
DEFAULT = {'theme':'light','task':'ultra','compare':False}
UI_PREFERENCES = {'ui':'classic','atlas_view':'console'}
UI_PREFERENCE_FILE = 'ui_preference.json'
MODEL_SCRIPTS = {'/ultra-model.js': ('ultra', 'boost'), '/day-model.js': ('day', 'forest')}


def static_asset(path_name):
    path_name = path_name.split('?', 1)[0]
    if path_name in ('', '/'):
        path_name = '/atlas.html'
    clean = path_name[1:] if path_name.startswith('/') else path_name
    if '/' in clean:
        parts = clean.split('/')
        if (len(parts) == 3 and parts[0] == 'data' and parts[1] == 'ultra-x'
                and parts[2].endswith('.f32')
                and all(c.isalnum() or c in '_-' for c in parts[2][:-4])):
            candidate = WEB / parts[0] / parts[1] / parts[2]
        else:
            return None
    else:
        candidate = ASSETS.get(clean)
        if (candidate is None and clean and '.' in clean
                and all(c.isalnum() or c in '_.-' for c in clean)):
            candidate = WEB / clean
    if candidate is None:
        return None
    try:
        candidate.resolve().relative_to(WEB.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        ingest.init(db)
        runs.init(db)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS turbines(id TEXT PRIMARY KEY, rated_kw INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, prefs TEXT NOT NULL);
        """)
        db.executemany('INSERT OR IGNORE INTO turbines VALUES (?,?)',
                       [(f'F{i:02}',5000 if i in (8,12) else 5270)
                        for i in (1,2,5,6,8,11,12,13,14,15)])
        db.execute('INSERT OR IGNORE INTO settings VALUES(1,?)',(json.dumps(DEFAULT),))


def entitlements():
    # Replace with verified licensing policy before commercial release.
    return dict(mode='review', features=['dashboard','forecast','analysis','auto','gx','stage15','month14','lab','units','data','models','settings'])


def workspace():
    with closing(sqlite3.connect(DB)) as db:
        return dict(station='十机风电场', version='1.5',demo=DB.parent.name=='WindDesk-Atlas-History', access=entitlements(),
                    turbines=dict(db.execute('SELECT id,rated_kw FROM turbines ORDER BY id')),
                    prefs=json.loads(db.execute('SELECT prefs FROM settings WHERE id=1').fetchone()[0]))


def ui_preference_path():
    return DB.parent / UI_PREFERENCE_FILE


def read_ui_preference():
    preference = dict(UI_PREFERENCES)
    try:
        raw = json.loads(ui_preference_path().read_text(encoding='utf-8'))
        if isinstance(raw, dict):
            if raw.get('ui') in ('atlas', 'classic'):
                preference['ui'] = raw['ui']
            if raw.get('atlas_view') in ('console', 'cockpit'):
                preference['atlas_view'] = raw['atlas_view']
    except (OSError, ValueError, TypeError):
        pass
    return preference


def write_ui_preference(params):
    if not isinstance(params, dict):
        raise ValueError('界面偏好格式错误')
    preference = read_ui_preference()
    if 'ui' in params:
        if params['ui'] not in ('atlas', 'classic'):
            raise ValueError('界面风格无效')
        preference['ui'] = params['ui']
    if 'atlas_view' in params:
        if params['atlas_view'] not in ('console', 'cockpit'):
            raise ValueError('风迹视图无效')
        preference['atlas_view'] = params['atlas_view']
    path = ui_preference_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(preference, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    temp.replace(path)
    return preference


def materialize_demo_seed(destination):
    compressed = ROOT / 'demo12.seed.zst'
    temp = destination.with_suffix('.part')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if compressed.is_file():
        try:
            try:
                from compression import zstd
                with zstd.open(compressed, 'rb') as src, temp.open('wb') as dst:
                    shutil.copyfileobj(src, dst, 256 * 1024)
            except ImportError:
                subprocess.run(['zstd', '-d', '-q', '-f', str(compressed), '-o', str(temp)], check=True)
            temp.replace(destination)
            return
        except Exception:
            temp.unlink(missing_ok=True)
            raise
    seed = ROOT / 'demo12.seed'
    if not seed.exists():
        seed = ROOT / 'build' / 'demo12.seed'
    shutil.copyfile(seed, temp)
    temp.replace(destination)


class Handler(BaseHTTPRequestHandler):
    def allowed(self):
        return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'

    def start(self, mime, size, cache='no-cache'):
        self.send_response(200)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(size))
        self.send_header('Cache-Control',cache)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','SAMEORIGIN')
        self.end_headers()

    def reply(self, obj):
        data=json.dumps(obj).encode()
        self.start('application/json',len(data),'no-store')
        self.wfile.write(data)

    def model_script_asset(self, task, variable):
        path = ROOT / 'models' / f'{task}.wdmodel'
        if not path.is_file():
            return None
        stat = path.stat()
        etag = f'"{stat.st_size:x}-{stat.st_mtime_ns:x}-{task}"'
        if self.headers.get('If-None-Match') == etag:
            return b'', etag
        raw = path.read_bytes()
        marker, tail = b'"models":', b',"sha256":'
        start, stop = raw.find(marker), raw.rfind(tail)
        if start >= 0 and stop > start:
            payload = raw[start + len(marker):stop]
        else:
            payload = json.dumps(json.loads(raw)['models'], ensure_ascii=False,
                                 separators=(',', ':')).encode('utf-8')
        return b'const ' + variable.encode('ascii') + b'=' + payload + b';\r\n', etag

    def send_asset(self, data, mime, etag, size=None):
        stat = size
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(stat if stat is not None else len(data)))
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('ETag', etag)
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('X-Frame-Options', 'SAMEORIGIN')
        self.end_headers()
        if data is not None:
            self.wfile.write(data)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == '/api/auto':
            with UPLOAD:
                return self.reply(worker.status())
        if self.path == '/api/safety':
            with UPLOAD:
                return self.reply(dict(items=SAFETY.catalogue(),notice=SAFETY.notice))
        if self.path == '/api/workspace':
            return self.reply(workspace())
        if self.path == '/api/ui-preference':
            return self.reply(read_ui_preference())
        if self.path == '/api/registry':
            with closing(sqlite3.connect(DB,timeout=30)) as db:
                return self.reply(dict(packages=runs.catalogue(db),history=runs.history(db),suggest=operations.suggest(db)))
        if self.path == '/api/inventory':
            with closing(sqlite3.connect(DB,timeout=30)) as db:
                return self.reply(ingest.inventory(db))
        clean=self.path.split('?',1)[0]
        if clean in MODEL_SCRIPTS:
            task,variable=MODEL_SCRIPTS[clean]
            built=self.model_script_asset(task,variable)
            if not built:
                return self.send_error(404)
            data,etag=built
            if not data:
                self.send_response(304)
                self.send_header('ETag',etag)
                self.send_header('Cache-Control','no-cache')
                self.end_headers()
                return
            return self.send_asset(data,'text/javascript',etag)
        path=static_asset(self.path)
        if not path:
            return self.send_error(404)
        stat=path.stat()
        etag=f'"{stat.st_size:x}-{stat.st_mtime_ns:x}"'
        if self.headers.get('If-None-Match')==etag:
            self.send_response(304)
            self.send_header('ETag',etag)
            self.send_header('Cache-Control','no-cache')
            self.end_headers()
            return
        self.send_response(200)
        self.send_header('Content-Type',STATIC_MIME[path.suffix])
        self.send_header('Content-Length',str(stat.st_size))
        self.send_header('Cache-Control','no-cache')
        self.send_header('ETag',etag)
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','SAMEORIGIN')
        self.end_headers()
        with path.open('rb') as src:
            shutil.copyfileobj(src,self.wfile,256*1024)

    def ui_preference_post(self):
        if not self.allowed() or self.headers.get('Origin') != 'http://' + self.headers.get('Host', ''):
            return self.send_error(403)
        if self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 512:
                raise ValueError
            params = json.loads(self.rfile.read(size))
            with UPLOAD:
                return self.reply(write_ui_preference(params))
        except (ValueError, TypeError, KeyError, OSError):
            return self.send_error(400)

    def do_POST(self):
        self.connection.settimeout(90)
        if self.path == '/api/ui-preference':
            return self.ui_preference_post()
        if self.path == '/api/atlas':
            return self.atlas_post()
        if getattr(self.server,'stopping',False):
            return self.send_error(503)
        return self.post()

    def atlas_post(self):
        if not self.allowed() or self.headers.get('Origin') != 'http://' + self.headers.get('Host', ''):
            return self.send_error(403)
        if self.headers.get_content_type() != 'application/json':
            return self.send_error(415)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 32768:
                raise ValueError('空文件或大小超限')
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError('文件传输不完整')
            params = json.loads(data)
            if getattr(self.server, 'stopping', False):
                return self.send_error(503)
            action = params.get('action') if isinstance(params, dict) else None
            if action in ('replay', 'champions', 'champion_infer', 'champion_job', 'launch'):
                return self.reply(winddesk_extension.dispatch(ROOT / 'atlas', DB.parent, params))
            with UPLOAD:
                return self.reply(winddesk_extension.dispatch(ROOT / 'atlas', DB.parent, params))
        except (ValueError, KeyError, TypeError, OverflowError, AttributeError, RecursionError) as e:
            return self.reply({'error': str(e)[:230]})
        except sqlite3.Error:
            return self.reply({'error': '本机数据库写入或读取失败，请检查磁盘空间、权限及占用情况'})
        except Exception:
            import traceback
            traceback.print_exc()
            return self.reply({'error': '处理失败，请检查文件格式和启动窗口的详细信息'})

    def post(self):
        if not self.allowed() or self.headers.get('Origin')!='http://'+self.headers.get('Host',''):
            return self.send_error(403)
        if self.path in ('/api/auto','/api/gx'):
            try:
                size=int(self.headers.get('Content-Length',0))
                if self.headers.get_content_type()!='application/json' or not 0<size<=8192:
                    return self.send_error(400)
                p=json.loads(read_bounded_body(self.rfile,size,8192,deadline_seconds=15))
                if not isinstance(p,dict):raise ValueError('参数错误')
                with UPLOAD:
                    if getattr(self.server,'stopping',False):
                        return self.send_error(503)
                    if self.path=='/api/auto':return self.reply(worker.control(p))
                    with closing(sqlite3.connect(DB)) as db:return self.reply(guangxi.evaluate(db,p))
            except (ValueError,TypeError,KeyError,sqlite3.Error,OverflowError,TimeoutError,OSError) as e:
                return self.reply(dict(error=str(e)))
        if self.path in ('/api/backup','/api/restore','/api/shutdown'):
            if self.headers.get_content_type()!='application/json':
                return self.send_error(415)
            try:
                self.connection.settimeout(15)
                size=int(self.headers.get('Content-Length',0))
                if not 0<size<=512:
                    return self.send_error(400)
                params=json.loads(read_bounded_body(self.rfile,size,512,deadline_seconds=15))
                with UPLOAD, closing(sqlite3.connect(DB)) as db:
                    if getattr(self.server,'stopping',False):
                        return self.send_error(503)
                    if self.path=='/api/backup':
                        return self.reply(dict(id=SAFETY.save(db,'manual')))
                    if self.path=='/api/restore':
                        before=SAFETY.restore(db,params['id'])
                        worker.load(db)
                        worker.s['enabled']=False
                        worker.save(db)
                        return self.reply(dict(before=before))
                    SAFETY.save(db,'exit')
                    worker.stop.set()
                    self.server.stopping=True
                    threading.Thread(target=self.server.shutdown).start()
                    return self.reply(dict(ok=True))
            except (KeyError,TypeError,ValueError,TimeoutError) as e:
                return self.reply(dict(error=str(e)))
            except (OSError,sqlite3.Error):
                logging.exception('Snapshot operation failed')
                return self.reply(dict(error='操作失败，请检查备份文件、可用空间及写入权限。'))
        if self.path in ('/api/ingest','/api/features','/api/register','/api/report','/api/execute','/api/package','/api/run','/api/result','/api/snapshot','/api/activate'):
            upload=self.path=='/api/ingest'
            mime='application/octet-stream' if upload else 'application/json'
            if self.headers.get_content_type()!=mime:
                return self.send_error(415)
            try:
                size=int(self.headers.get('Content-Length',0))
                max_size=128*1024**2 if upload else 24*1024**2 if self.path=='/api/register' else 1024
                if not 0<size<=max_size:
                    raise ValueError('空文件或大小超限')
                self.connection.settimeout(90)
                with reserve_upload_budget(size):
                    # Read and parse request body BEFORE acquiring UPLOAD so slow
                    # uploads never block backup/restore/status endpoints.
                    data=read_bounded_body(self.rfile,size,max_size,deadline_seconds=90)
                    params=None if upload else json.loads(data)
                    with UPLOAD, closing(sqlite3.connect(DB,timeout=30)) as db:
                        if getattr(self.server,'stopping',False):
                            return self.send_error(503)
                        if upload:
                            result=ingest.ingest(db,data)
                        else:
                            if self.path=='/api/execute':
                                return operations.stream(self,db,params)
                            if self.path=='/api/report':
                                with db:
                                    db.execute('BEGIN')
                                    data=reports.export(db,params['ids'],params['target'])
                                self.start('application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',len(data))
                                return self.wfile.write(data)
                            if self.path=='/api/features':
                                result=runs.features_for(db,params['task'],params['when'],params.get('hash'))
                                result['input_hash']=digest(result['input'])
                            else:
                                result=runs.dispatch(db,self.path,params)
                return self.reply(result)
            except BufferError as e:
                body=json.dumps({'error':str(e)[:230]},ensure_ascii=False).encode('utf-8')
                self.send_response(429)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(body)))
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                return self.wfile.write(body)
            except (ValueError,KeyError,TypeError,OverflowError,AttributeError,RecursionError,TimeoutError) as e:
                return self.reply({'error':str(e)[:230]})
            except sqlite3.Error:
                return self.reply({'error':'本机数据库写入或读取失败，请检查磁盘空间、权限及占用情况'})
            except Exception:
                import traceback
                traceback.print_exc()
                return self.reply({'error':'处理失败，请检查文件格式和启动窗口的详细信息'})
        if self.path!='/api/settings' or self.headers.get_content_type()!='application/json':
            return self.send_error(403)
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=512:
                raise ValueError
            v=json.loads(read_bounded_body(self.rfile,size,512,deadline_seconds=15))
            if (not isinstance(v,dict) or v.keys()!=DEFAULT.keys() or v['theme'] not in ('dark','light')
                    or v['task'] not in ('ultra','day') or type(v['compare']) is not bool):
                raise ValueError
        except (ValueError,TimeoutError,OSError):
            return self.send_error(400)
        with UPLOAD:
            if getattr(self.server,'stopping',False):
                return self.send_error(503)
            with closing(sqlite3.connect(DB)) as db, db:
                db.execute('UPDATE settings SET prefs=? WHERE id=1',(json.dumps(v),))
        self.reply(v)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-browser',action='store_true')
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--demo',action='store_true')
    args=parser.parse_args()
    if args.demo:
        DB=DB.parent.parent/'WindDesk-Atlas-History'/DB.name
    SAFETY=Safety(DB)
    logging.basicConfig(filename=DB.parent/'winddesk.log',encoding='utf8',level=logging.INFO,
                        format='%(asctime)s %(levelname)s %(message)s')
    had_workspace = DB.exists()
    SAFETY.begin()
    if args.demo and not DB.exists():
        materialize_demo_seed(DB)
    init()
    worker=automation.Worker(DB,UPLOAD,args.demo)
    if had_workspace:
        SAFETY.auto('auto')
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as http:
        threading.Thread(target=worker.loop,daemon=True).start()
        url=f'http://127.0.0.1:{http.server_port}/'
        print('WindDesk V1.5  '+url+'   Ctrl+C to stop',flush=True)
        if not args.no_browser:
            try:
                os.startfile(url)
            except (AttributeError,OSError):
                webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            with UPLOAD:
                worker.stop.set()
                http.stopping=True
                SAFETY.auto('exit')
        SAFETY.finish()

