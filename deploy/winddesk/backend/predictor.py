"""WindDesk standalone prediction and model packaging. No HTTP or database dependency."""
import argparse
import base64
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ENGINE='winddesk-cpu-1'
UNITS={f'F{i:02}':5000 if i in (8,12) else 5270 for i in (1,2,5,6,8,11,12,13,14,15)}
SCHEMAS={'wind-ultra-B-1':'ultra','wind-day-ET-1':'day'}
VERSIONS={'ultra':'XGB-B','day':'ET-1'}
ROOT=Path(__file__).resolve().parent
NODE=struct.Struct('<hhf')
FLOAT=struct.Struct('<f')

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def require(ok,msg='模型结构或节点不符合规范'):
    if not ok:
        raise ValueError(msg)

def number(x):
    return type(x) in (int,float) and math.isfinite(x)

def f32(x):
    return FLOAT.unpack(FLOAT.pack(x))[0]

def manifest(task,version):
    require(task in VERSIONS,'不支持的预测任务')
    require(isinstance(version,str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,31}',version),'版本号须为 1 至 32 位字母、数字或 ._-，首位为字母或数字')
    ultra=task=='ultra'
    return dict(format='winddesk-model-1',task=task,version=version,engine=ENGINE,station='QK',
        algorithm='XGBoost-B' if ultra else 'ExtraTrees',input=task+'-input-1',
        features={'unit':298,'cluster':202} if ultra else {'weather':10},
        steps=16 if ultra else 96,minutes=15,unit='MW',capacities_kw=UNITS,
        direct_limit_kw=51270 if ultra else None,
        aggregation=['direct','sum'] if ultra else ['sum'])

def package(task,version,models):
    body=dict(manifest=manifest(task,version),models=models)
    return dict(**body,sha256=digest(body))

def check_tree(node,limit,depth=0):
    if number(node):
        require(0<=node<=limit)
        return
    require(depth<21 and isinstance(node,list) and len(node)==4)
    key,threshold,left,right=node
    require(type(key) is int and 0<=key<10 and number(threshold))
    check_tree(left,limit,depth+1)
    check_tree(right,limit,depth+1)

def decode_model(model,width):
    require(isinstance(model,list) and len(model)==2)
    base,code=model
    require(number(base) and abs(base)<=1e6 and isinstance(code,str) and code)
    buf=base64.b64decode(code,validate=True)
    offset=0
    roots=[]
    while offset<len(buf):
        require(offset+2<=len(buf))
        n=int.from_bytes(buf[offset:offset+2],'little')
        offset+=2
        require(0<n<=32767 and offset+n*8<=len(buf) and len(roots)<4096)
        roots.append(offset)
        for i in range(n):
            left,key,val=NODE.unpack_from(buf,offset+8*i)
            require(abs(val)<=1e20 and (left==-1 or (i<left<n-1 and (key if key>=0 else ~key)<width)))
        offset+=8*n
    return f32(base),buf,roots

def boost(model,x):
    value,buf,roots=model
    for root in roots:
        pos=root
        while True:
            left,key,split=NODE.unpack_from(buf,pos)
            if left==-1:
                value=f32(value+split)
                break
            v=x[key if key>=0 else ~key]
            go_left=key<0 if v is None else v<split
            pos=root+8*(left if go_left else left+1)
    return value

def forest(trees,x):
    y=0.
    for node in trees:
        while type(node) is list:
            node=node[2 if x[node[0]]<=node[1] else 3]
        y+=node
    return y/len(trees)

def vector(row,width,nullable=0):
    require(isinstance(row,list) and len(row)==width,'输入特征维度错误')
    require(all((v is None and i<nullable) or (number(v) and abs(v)<1e10) for i,v in enumerate(row))
            and (not nullable or any(v is not None for v in row[:nullable])),'输入特征缺失或越界')
    return [None if v is None else f32(v) for v in row]

def stamp(value,pattern):
    require(isinstance(value,str),'缺少时间字段')
    t=datetime.strptime(value,pattern)
    require(t.strftime(pattern)==value and t.minute%15==0 and 2000<=t.year<=2100,'时间格式或粒度错误')
    return t

class Model:
    def __init__(self,pack):
        require(isinstance(pack,dict) and set(pack)=={'manifest','models','sha256'},'请选择 .wdmodel 标准包')
        m=pack['manifest']
        require(isinstance(m,dict) and isinstance(m.get('task'),str),'缺少模型清单')
        task=m['task']
        require(m==manifest(task,m.get('version')),'模型清单与任务、场站或特征协议不符')
        require(pack['sha256']==digest(dict(manifest=m,models=pack['models'])),'模型校验失败，请重新封装')
        self.key=pack['sha256']
        self.meta=m
        self.models={}
        ultra=task=='ultra'
        targets=[*UNITS]+(['cluster'] if ultra else [])
        self.mix=pack['models'].get('fusion') if isinstance(pack['models'],dict) else None
        self.r5=self.mix.get('r5') if isinstance(self.mix,dict) else None
        if self.r5 is not None:
            require(set(self.mix)=={'r5'} and type(self.r5) is list and len(self.r5)==(3 if ultra else 2))
            require(all(number(v) and abs(v)<=1.5 for v in self.r5))
        elif self.mix is not None:
            require(isinstance(self.mix,dict) and set(self.mix)=={'bias','curve','weights'})
            for name,n in [('bias',4),('curve',21),('weights',3)]:
                v=self.mix[name]
                require(type(v) is list and len(v)==n and all(number(a) and abs(a)<100 for a in v))
            require(all(0<=v<=1.5 for v in self.mix['weights']))
        require(isinstance(pack['models'],dict) and set(pack['models'])==set(targets)|({'fusion'} if self.mix is not None else set()),'机组清单不匹配')
        for k in targets:
            group=pack['models'][k]
            require(isinstance(group,list) and 1<=len(group)<=256)
            if ultra:
                require(len(group)==16,'超短期必须恰有 16 个时效')
                self.models[k]=[decode_model(a,202 if k=='cluster' else 298) for a in group]
            else:
                for tree in group:
                    check_tree(tree,UNITS[k]/1000)
                self.models[k]=group

    def run(self,obj,progress=lambda *args:None):
        m=self.meta
        require(isinstance(obj,dict) and obj.get('schema')==m['input'],'输入协议与模型不匹配')
        issue=stamp(obj.get('issue'),'%Y-%m-%d %H:%M')
        x=obj.get('x')
        series={}
        if m['task']=='ultra':
            require(isinstance(x,dict) and set(x)==set(self.models),'需要 10 台机组和集群的输入')
            start=issue+timedelta(minutes=15)
            for k,group in self.models.items():
                width=202 if k=='cluster' else 298
                row=vector(x[k],width,width-106)
                limit=UNITS.get(k,m['direct_limit_kw'])
                series[k]=[min(limit,max(0,boost(model,row)))/1000 for model in group]
                progress(48+44*len(series)//len(self.models),("集群" if k=="cluster" else k)+" 超短期预测完成")
        else:
            start=stamp(obj.get('day'),'%Y-%m-%d')
            require(issue<start-timedelta(hours=15),'GFS 批次晚于或等于截止时间')
            require(isinstance(x,list) and len(x)==96,'日前应输入 96 行')
            rows=[vector(row,10) for row in x]
            for k,group in self.models.items():
                series[k]=[forest(group,row) for row in rows]
                progress(48+44*len(series)//len(self.models),k+" 日前预测完成")
        if self.r5:
            lo,hi=self.r5[:2]
            def factor(p):
                return lo+(hi-lo)*min(1,max(0,(p-10.432)/21))
            if m['task']=='ultra':
                last=x['cluster'][90]*52.16
                series['cluster']=[min(51.27,max(0,p*factor(p)+self.r5[2]*(last-p)*(15-i)/15))
                                   for i,p in enumerate(series['cluster'])]
            else:
                for i in range(96):
                    scale=factor(sum(series[k][i] for k in UNITS))
                    for k in UNITS:
                        series[k][i]=min(UNITS[k]/1000,max(0,scale*series[k][i]))
        elif self.mix:
            b=self.mix['bias']
            curve=self.mix['curve']
            alpha,beta,gamma=self.mix['weights']
            if m['task']=='ultra':
                require(isinstance(obj.get('met14'),list) and len(obj['met14'])==16,'融合模型需从原始数据新建预测')
                wind=[vector(v,2) for v in obj['met14']]
                last=x['cluster'][90]*52.16
            else:
                wind=[v[:2] for v in rows]
                last=0
            for i,(u,v) in enumerate(wind):
                speed=min(20,max(0,b[0]+b[1]*math.hypot(u,v)+b[2]*u+b[3]*v))
                j=min(int(speed),19)
                power=curve[j]+(speed-j)*(curve[j+1]-curve[j])
                if m['task']=='ultra':
                    series['cluster'][i]=min(51.27,max(0,alpha*series['cluster'][i]+beta*power+gamma*last))
                else:
                    for k in UNITS:
                        series[k][i]=min(UNITS[k]/1000,max(0,alpha*series[k][i]+beta*power*UNITS[k]/52160))
        series['sum']=[sum(row) for row in zip(*(series[k] for k in UNITS))]
        stamps=[(start+timedelta(minutes=15*i)).strftime('%Y-%m-%d %H:%M') for i in range(m['steps'])]
        return dict(manifest=m,model_hash=self.key,input_hash=digest(obj),stamps=stamps,series=series)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    make=sub.add_parser('pack')
    make.add_argument('legacy',type=Path)
    make.add_argument('output',type=Path)
    make.add_argument('--version')
    run=sub.add_parser('predict')
    run.add_argument('package',type=Path)
    run.add_argument('sample',type=Path)
    run.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.command=='pack':
        old=json.loads(args.legacy.read_text(encoding='utf-8-sig'))
        result=package(SCHEMAS[old['schema']],args.version or old['version'],old['models'])
        Model(result)
    else:
        engine=Model(json.loads(args.package.read_bytes()))
        result=engine.run(json.loads(args.sample.read_bytes()))
    args.output.write_bytes(canonical(result))
