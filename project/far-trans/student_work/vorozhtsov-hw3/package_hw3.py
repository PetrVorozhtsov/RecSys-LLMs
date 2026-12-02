"""Documented visible-session derivative and complete local submission archive."""
import hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()

def export():
    session_root=Path.home()/'.codex/sessions'
    candidates=list(session_root.rglob('*01a23639-c2f6-7d83-b079-ca930d54b0f1.jsonl'))
    if len(candidates)!=1:raise RuntimeError('Expected exactly one current chat log')
    source=candidates[0];raw=source.read_bytes();selected=[];started=False
    allowed={'function_call','function_call_output','custom_tool_call','custom_tool_call_output','agent_message'}
    for line_no,line in enumerate(raw.decode('utf-8').splitlines(),1):
        row=json.loads(line);p=row.get('payload',{})
        if row.get('type')!='response_item' or not isinstance(p,dict):continue
        typ=p.get('type');role=p.get('role')
        if typ=='message' and role=='user':
            text='\n'.join(c.get('text','') for c in p.get('content',[]) if isinstance(c,dict))
            if 'Теперь давай выполним задание 3' in text:started=True
        keep=typ in allowed or (typ=='message' and (role=='user' or (role=='assistant' and p.get('phase') in ['commentary','final','final_answer'])))
        if started and keep:selected.append({'source_line':line_no,'timestamp':row.get('timestamp'),'type':'response_item','payload':p})
    if not selected:raise ValueError('HW3 action request not found')
    metadata={'format':'documented-coursework-derivative-v2','source_file':source.name,'source_snapshot_sha256':sha(raw),
        'scope':'Current HW3 execution request onwards, including colleague-file steering; visible messages, generated code, calls and results preserved.',
        'omitted':'Private reasoning, system/developer messages and internal bookkeeping. Pre-HW3 discussion is outside this snapshot.',
        'note':'Snapshot taken during final packaging; subsequent packaging/final messages may be absent. Original HW2 documented export is included separately as reused-inference provenance.'}
    output=ROOT/'submission/vorozhtsov_petr_session3_session.jsonl'
    data=('\n'.join(json.dumps(r,ensure_ascii=False) for r in [metadata]+selected)+'\n').encode('utf-8');output.write_bytes(data)
    manifest={'source_snapshot_sha256':sha(raw),'export_sha256':sha(data),'records':len(selected),'metadata':metadata}
    (ROOT/'submission/session_export_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return output

def package():
    sub=ROOT/'submission';sub.mkdir(exist_ok=True)
    session=export(); archive=sub/'vorozhtsov_petr_hw3_submission.zip'
    files=[]
    for p in ROOT.rglob('*'):
        rel=p.relative_to(ROOT)
        if not p.is_file() or any(x in ['__pycache__','.git','render_check'] for x in rel.parts):continue
        if p.name == 'student_verify_full_original.py':continue
        if p.suffix.lower() in ['.pyc','.zip','.png','.gguf','.exe','.dll']:continue
        files.append((p,rel))
    # Preserve the already documented original model-execution provenance too.
    prior=ROOT.parents[1]/'hw 8/solution/submission/ai_sessions'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,rel in files:z.write(p,'vorozhtsov_hw3/'+rel.as_posix())
        if prior.exists():
            for p in prior.iterdir():
                if p.is_file():z.write(p,'vorozhtsov_hw3/reused_hw2_ai_sessions/'+p.name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert z.read('vorozhtsov_hw3/submission/'+session.name)==session.read_bytes()
        assert z.read('vorozhtsov_hw3/submission/vorozhtsov_petr_session3_report.pdf')==(sub/'vorozhtsov_petr_session3_report.pdf').read_bytes()
    print(json.dumps({'archive':str(archive),'bytes':archive.stat().st_size,'sha256':sha(archive.read_bytes()),'export_records':json.loads((sub/'session_export_manifest.json').read_text())['records']},indent=2))

if __name__=='__main__':package()
