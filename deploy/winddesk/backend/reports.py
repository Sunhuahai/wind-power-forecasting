"""Fill the offline WindDesk workbook template; Excel is not required at runtime."""
from copy import deepcopy
from datetime import datetime
from io import BytesIO
import xml.etree.ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED
from predictor import ROOT, UNITS, require
import runs

NS='http://schemas.openxmlformats.org/spreadsheetml/2006/main'
ET.register_namespace('x',NS)
def tag(k):
    return '{'+NS+'}'+k

def date_number(s):
    return (datetime.fromisoformat(s)-datetime(1899,12,30)).total_seconds()/86400

def fill(xml,rows):
    sheet=ET.fromstring(xml)
    data=sheet.find(tag('sheetData'))
    styles=list(data)[-2:]
    for row in styles:
        data.remove(row)
    for i,values in enumerate(rows,7):
        row=deepcopy(styles[(i-7)%2])
        row.set('r',str(i))
        assert len(row)==len(values)
        for j,(cell,v) in enumerate(zip(row,values)):
            cell.set('r',chr(66+j)+str(i))
            if isinstance(v,tuple):
                formula,v=v
                ET.SubElement(cell,tag('f')).text=formula
            if isinstance(v,str):
                cell.set('t','str')
            if v is not None:
                ET.SubElement(cell,tag('v')).text=str(v)
        data.append(row)
    dimension=sheet.find(tag('dimension'))
    if dimension is not None:
        dimension.set('ref','A1:'+row[-1].get('r'))
    return ET.tostring(sheet,encoding='utf-8',xml_declaration=True)

def export(db,ids,target):
    require(isinstance(ids,list) and 1<=len(ids)<=4 and all(type(i)is int for i in ids)
            and len(set(ids))==len(ids),'请选择 1 至 4 个不同批次')
    records=[runs.get(db,i) for i in ids]
    require(len(set(r['task'] for r in records))==1,'请选择同一预测任务')
    require(target in records[0]['series'],'该任务没有所选对象')
    name={'cluster':'集群整体','sum':'逐机求和'}.get(target,target)
    summary,details,fleet=[],[],[]
    for r in records:
        start=len(details)+7
        series=r['series']
        pred=series[target]
        obs=r['actuals'].get(target,r['actuals']['cluster'])
        errs=[]
        for j,(ts,p,a) in enumerate(zip(r['stamps'],pred,obs)):
            row=start+j
            diff=None if a is None else p-a
            if diff is not None:
                errs.append(abs(diff))
            details.append([r['id'],date_number(ts),p,a,
                (f'IF(E{row}="","",D{row}-E{row})',diff if a is not None else ''),
                (f'IF(E{row}="","",ABS(F{row}))',abs(diff) if a is not None else '')])
            values=[series[k][j] for k in UNITS]
            fleet.append([r['id'],date_number(ts),series['cluster'][j] if 'cluster' in series else None,
                          (f'SUM(F{row}:O{row})',series['sum'][j]),*values])
        end=start+len(pred)-1
        band=lambda col:f"'功率明细'!{col}{start}:{col}{end}"
        summary.append([r['id'],'超短期' if r['task']=='ultra' else '日前',name,r['manifest']['version'],
            date_number(r['when']),date_number(r['info']['gfs']),
            (f"'功率明细'!D{start}",pred[0]),(f'MAX({band("D")})',max(pred)),
            (f'SUM({band("D")})/4',sum(pred)/4),(f'COUNT({band("E")})',len(errs)),
            (f'IF(K{len(summary)+7}=0,"",AVERAGE({band("G")}))',sum(errs)/len(errs) if errs else ''),
            (f'IF(K{len(summary)+7}=0,"",SQRT(SUMSQ({band("F")})/K{len(summary)+7}))',
             (sum(e**2 for e in errs)/len(errs))**.5 if errs else '')])
    sheets={f'xl/worksheets/sheet{i}.xml':rows for i,rows in enumerate([summary,details,fleet],1)}
    out=BytesIO()
    with ZipFile(ROOT/'report.xlsx') as src, ZipFile(out,'w',ZIP_DEFLATED) as dest:
        for path in src.namelist():
            payload=src.read(path)
            dest.writestr(path,fill(payload,sheets[path]) if path in sheets else payload)
    return out.getvalue()
