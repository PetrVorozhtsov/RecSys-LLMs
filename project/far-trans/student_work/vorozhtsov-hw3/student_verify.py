"""Deterministic 20-row FAR-Trans spot check and optional full HW3 journal audit.

Samples ALL raw transactions, including Sell, initial positions and future rows.
Uses Python 3.11+ standard library. Never runs a model or certifies personal work.
"""
import argparse,csv,hashlib,json,math,statistics,subprocess,sys
from collections import defaultdict
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'legacy'))
from risk_features import calculate_metrics

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sample_rows(rows,size=20,seed=42):
    if not 1<=size<=len(rows):raise ValueError('Sample size outside population')
    def key(item):return hashlib.sha256(json.dumps([seed,*item],sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    return sorted(sorted(enumerate(rows,1),key=key)[:size])
def latest(rows,key,asof):
    result={}
    for r in rows:
        if r['timestamp'][:10]<asof and (r[key] not in result or r['timestamp']>result[r[key]]['timestamp']):result[r[key]]=r
    return result
def classify(r,cutoff,end,eligible,duplicate=False):
    if duplicate:return 'excluded_exact_duplicate'
    if int(r['transactionID'])<0:return 'excluded_initial_position'
    if r['transactionType']!='Buy':return 'not_Buy'
    if r['ISIN'] not in eligible:return 'ineligible_asset'
    if r['timestamp'][:10]<cutoff:return 'historical_Buy'
    if r['timestamp'][:10]<end:return 'evaluation_Buy'
    return 'outside_window'
def window_metrics(observations,asof):
    lower=(date.fromisoformat(asof)-timedelta(days=90)).isoformat()
    window=sorted((d,p) for d,p in observations if lower<=d<asof and math.isfinite(p) and p>0)
    returns=[];peak=0.;maximum=0.;pair=None
    for i,(d,p) in enumerate(window):
        if p>peak:peak=p;peakdate=d
        dd=1-p/peak
        if pair is None or dd>maximum:maximum=dd;pair=[peakdate,peak,d,p]
        if i and 0<(date.fromisoformat(d)-date.fromisoformat(window[i-1][0])).days<=7:returns.append(math.log(p/window[i-1][1]))
    computed=calculate_metrics(window,asof)
    vol=statistics.stdev(returns) if len(returns)>1 else None
    if computed['unknown_reason'] is None:
        assert math.isclose(maximum,computed['metrics'][1],abs_tol=1e-12)
        assert math.isclose(vol,computed['metrics'][0],abs_tol=1e-12)
    return dict(computed,independent_drawdown=maximum if window else None,independent_volatility=vol,peak_and_subsequent_trough=pair)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--sample-size',type=int,default=20);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--cutoff',default='2021-06-01');p.add_argument('--horizon-days',type=int,default=30)
    p.add_argument('--experiment-dir',type=Path,default=ROOT)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--sample-only',action='store_true');mode.add_argument('--full-audit',action='store_true')
    p.add_argument('--output-dir',type=Path,default=ROOT/'validation'/datetime.now().strftime('sample20_%Y%m%d_%H%M%S'))
    a=p.parse_args();data=a.data_dir.resolve();exp=a.experiment_dir.resolve();out=a.output_dir.resolve()
    names=['transactions.csv','asset_information.csv','customer_information.csv','close_prices.csv']
    for n in names:
        if not (data/n).is_file():p.error('Missing '+str(data/n))
    if a.horizon_days<=0:p.error('horizon-days must be positive')
    end=(date.fromisoformat(a.cutoff)+timedelta(days=a.horizon_days)).isoformat()
    artifacts=all((exp/n).is_file() for n in ['outputs/main7/protocol.json','outputs/ablation2/responses.jsonl','outputs/hw3/predictions.jsonl','identity.json'])
    if a.full_audit and not artifacts:p.error('Full journal audit requires saved HW3 outputs: unpack the submission archive and set --experiment-dir')
    if a.full_audit and (a.cutoff!='2021-06-01' or a.horizon_days!=30):p.error('Full journal audit uses the frozen 2021-06-01 / 30-day protocol')
    if out in [data,exp]:p.error('Choose a new output directory')
    hashes={n:sha(data/n) for n in names};rows=load(data/'transactions.csv');chosen=sample_rows(rows,a.sample_size,a.seed)
    out.mkdir(parents=True,exist_ok=False)
    assets=load(data/'asset_information.csv');customers=load(data/'customer_information.csv');prices=load(data/'close_prices.csv')
    eligible=set(latest(assets,'ISIN',a.cutoff))&{r['ISIN'] for r in prices if r['timestamp'][:10]<a.cutoff and float(r['closePrice'])>0}
    byasset=defaultdict(dict)
    for r in prices:
        v=float(r['closePrice']);d=r['timestamp'][:10]
        if math.isfinite(v) and v>0:
            old=byasset[r['ISIN']].get(d)
            if old is not None and old!=v:raise ValueError('Conflicting close prices')
            byasset[r['ISIN']][d]=v
    selected={i for i,_ in chosen};seen=set();duplicates=set()
    for i,r in enumerate(rows,1):
        k=tuple(sorted(r.items()))
        if i in selected and k in seen:duplicates.add(i)
        seen.add(k)
    records=[]
    for i,r in chosen:
        record={'data_row_number':i,'raw_record':r,'status':'PASS','checks':[]}
        try:
            day=r['timestamp'][:10];date.fromisoformat(day);int(r['transactionID'])
            assert r['transactionType'] in ['Buy','Sell']
            asof=min(day,a.cutoff);am=latest(assets,'ISIN',asof).get(r['ISIN']);cm=latest(customers,'customerID',asof).get(r['customerID'])
            assert all(x is None or x['timestamp'][:10]<asof for x in [am,cm])
            record['metadata']={'asof_exclusive':asof,'asset_timestamp':am['timestamp'] if am else None,'customer_timestamp':cm['timestamp'] if cm else None}
            record['experiment_policy']=classify(r,a.cutoff,end,eligible,i in duplicates)
            record['risk_check']=window_metrics(list(byasset[r['ISIN']].items()),asof)
            record['checks']=['date_and_ID_parse','Buy_or_Sell_type','asof_metadata','experiment_inclusion_policy','pre_asof_price_window','independent_drawdown_and_volatility']
        except Exception as e:record['status']='FAIL';record['error']=type(e).__name__+': '+str(e)
        records.append(record)
    with (out/'sample20.jsonl').open('w',encoding='utf-8') as f:
        for r in records:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    with (out/'sample20_worksheet.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['data_row','transaction_id','asset','date','type','policy','price_count','unknown_reason','drawdown','volatility','status','my_calculation','my_notes'])
        for s in records:
            r=s['raw_record'];x=s.get('risk_check',{})
            w.writerow([s['data_row_number'],r['transactionID'],r['ISIN'],r['timestamp'],r['transactionType'],s.get('experiment_policy'),x.get('price_count'),x.get('unknown_reason'),x.get('independent_drawdown'),x.get('independent_volatility'),s['status'],'',''])
    full={'status':'SKIP','reason':'Explicit sample-only mode' if a.sample_only else 'Saved experiment artifacts unavailable. Raw transactions alone cannot verify model outputs or nDCG.'}
    if artifacts and not a.sample_only:
        launcher="import runpy; from pathlib import Path; s=runpy.run_path(%r); s['main'].__globals__['ROOT']=Path(%r); s['main']()"%(str(ROOT/'verify_experiment.py'),str(exp))
        cmd=[sys.executable,'-X','utf8','-c',launcher,'--data-dir',str(data),'--output-dir',str(out/'experiment_audit')]
        result=subprocess.run(cmd,cwd=exp,capture_output=True,encoding='utf-8')
        (out/'experiment_audit.log').write_text(result.stdout+result.stderr,encoding='utf-8')
        full={'status':'PASS' if result.returncode==0 else 'FAIL','exit_code':result.returncode,'log':'experiment_audit.log','scope':'All 15 journal checks, 900 scores, 9000 recommendation slots, 200 responses, 100 ablation pairs and 79 tests'}
    unchanged=hashes=={n:sha(data/n) for n in names};sample_pass=all(s['status']=='PASS' for s in records)
    status='FAIL' if not sample_pass or not unchanged or full['status']=='FAIL' else ('PASS' if full['status']=='PASS' else 'PARTIAL')
    summary={'status':status,'sample_status':'PASS' if sample_pass else 'FAIL','full_audit':full,'sample_size':len(records),'population_rows':len(rows),'seed':a.seed,'sampling':'Lowest SHA256(seed, original CSV data-row number, raw row); ALL rows, no cohort/date/label/outcome filtering','selected_data_rows':[i for i,_ in chosen],'source_sha256':hashes,'data_unchanged':unchanged,'cutoff':a.cutoff,'end_exclusive':end,'new_model_calls':0,'executor_identity':'Not inferred by this script; record personal execution and observations separately','created_msk':datetime.now(timezone(timedelta(hours=3))).isoformat()}
    (out/'verification_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    if status=='FAIL':raise SystemExit(1)

if __name__=='__main__':main()
