"""Frozen seven-vs-two feature ablation of the FAR-Trans risk Encoder.

Main7 reuses genuine HW2 inference; ablation2 makes new local model calls.
No selection, tuning, or retries based on future purchases or scores.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'legacy'))
import run_experiment as old
from risk_method import statistical_profile, normalize_profile, score_candidates
from vendor import starter

MAIN = ROOT / 'outputs/main7'
ABL = ROOT / 'outputs/ablation2'
OUT = ROOT / 'outputs/hw3'
ACTIVE = (0, 1)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def dump(path, value):
    old.write_json(path, value)

def mask(purchases):
    return [dict(p, bands=[b if j in ACTIVE else None for j,b in enumerate(p['bands'])]) for p in purchases]

def rank2(candidates, profile, features):
    profile = normalize_profile(profile)
    ranked = []
    for i, asset in enumerate(candidates):
        bands = features.get(asset, {}).get('bands', [None]*7)
        match = sum(1/3 if bands[j] is None else profile[j][bands[j]] for j in ACTIVE)/2
        ranked.append((.75*(1-i/(len(candidates)-1)) + .25*match, i, asset))
    return [x[2] for x in sorted(ranked, key=lambda x:(-x[0],x[1]))[:10]]

def prepare(data):
    if (ABL/'responses.jsonl').exists():
        raise ValueError('Existing ablation responses: do not overwrite preparation')
    ABL.mkdir(parents=True, exist_ok=True)
    cases = old.read_jsonl(MAIN/'cases.jsonl')
    protocol = old.read_json(MAIN/'protocol.json')
    # Freeze intervention and source provenance before any new inference.
    plan = {'question':'Does seven-feature LLM risk encoding improve ranking over the same-information statistical control?',
            'main':'Frozen HW2 seven-feature run, 100 actual inference calls; reused transparently',
            'ablation':'Retain volatility and maximum drawdown only in historical input and risk-match scorer',
            'active_metric_indices':list(ACTIVE), 'fixed':['cohort','cutoff','truth definition','candidate IDs and order','model weights','quantization','generation settings','rank prior weight .75','risk weight .25'],
            'normalization':'Mean over active dimensions: seven in main, two in ablation; risk-block weight remains .25',
            'hypothesis':'Removing five dimensions may change profile informativeness and recommendations; improvement not assumed',
            'selection':'All frozen 100 users; no filtering by future truth or measured score',
            'primary_metric':'All-user macro nDCG@10, empty truth zero',
            'secondary':'Nonempty-truth mean and count; invalid/fallback coverage; profile sensitivity; candidate recall',
            'inference':'100 fresh requests for ablation2; no retry based on content or quality; persist each attempt',
            'protocol_hash':protocol['protocol_hash'],
            'source_files':{n:sha(MAIN/n) for n in ['protocol.json','cases.jsonl','prompts.jsonl','responses.jsonl','model.json','metrics.json','candidate_features.json']},
            'development_only':True,'created_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}
    dump(ROOT/'study_plan.json',plan)
    prompts=[]; masked=[]
    features=old.read_json(MAIN/'candidate_features.json')
    for c in cases:
        c=dict(c,purchases=mask(c['purchases']))
        c['statistical_profile']=statistical_profile(c['purchases'])
        c['statistical_risk']=rank2(c['candidate_ids'],c['statistical_profile'],features)
        masked.append(c)
        prompt=old.make_prompt(c['purchases'])
        prompts.append({'user_id':c['user_id'],'protocol_hash':protocol['protocol_hash'],
                        'prompt_version':'risk-profile-v1-two-active-metrics', 'prompt':prompt,
                        'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()})
    old.write_jsonl(ABL/'cases.jsonl',masked)
    old.write_jsonl(ABL/'prompts.jsonl',prompts)
    dump(ABL/'protocol.json',protocol)
    dump(ABL/'timings.json',{'scope':'new two-feature inference; feature preparation reuses frozen as-of HW2 bands'})
    print('Frozen plan and 100 ablation inputs written.',flush=True)

def infer():
    from llm_runtime import LocalGenerator
    g=LocalGenerator(auto_start=True)
    old.infer(ABL,g.model_path,g.server_url)

def independent_ndcg(ids, truth):
    if not truth:return 0.
    ideal=sum(1/math.log2(i+1) for i in range(1,min(10,len(truth))+1))
    return sum(int(a in truth)/math.log2(i+1) for i,a in enumerate(ids[:10],1))/ideal

def paired(a,b):
    delta=[x-y for x,y in zip(a,b)]
    rng=random.Random(42)
    boot=sorted(sum(rng.choices(delta,k=len(delta)))/len(delta) for _ in range(10000))
    return {'mean_delta':sum(delta)/len(delta),'improved':sum(d>1e-12 for d in delta),
            'worse':sum(d< -1e-12 for d in delta),'ties':sum(abs(d)<=1e-12 for d in delta),
            'bootstrap_percentile_95':[boot[249],boot[9749]],'bootstrap_seed':42,'replicates':10000,
            'interpretation':'Descriptive paired user bootstrap, not a significance or causal claim'}

def analyze(data):
    started=time.perf_counter(); OUT.mkdir(parents=True,exist_ok=True)
    protocol=old.read_json(MAIN/'protocol.json'); plan=old.read_json(ROOT/'study_plan.json')
    for name,digest in plan['source_files'].items():
        assert sha(MAIN/name)==digest, 'Frozen main source changed: '+name
    for name,digest in protocol['source_sha256'].items():assert sha(data/name)==digest
    assets,_,_,truth,end,_=starter.load_data(data,protocol['cutoff'],30)
    assert sorted(assets)==protocol['eligible_assets'] and end==protocol['end_exclusive']
    assert old.read_json(ABL/'protocol.json')==protocol
    # Model settings are fixed across the original and the new ablation run.
    m7=old.read_json(MAIN/'model.json');m2=old.read_json(ABL/'model.json')
    for key in ['model_sha256','runtime_commit','quantization','temperature','seed','top_k','top_p','repeat_penalty','thinking','context_limit','max_new_tokens','grammar']:
        assert m7[key]==m2[key], 'Changed model setting: '+key
    import subprocess
    fresh=ROOT/'outputs/baselines_recheck'
    tick=time.perf_counter()
    subprocess.run([sys.executable,str(ROOT/'legacy/vendor/starter.py'),'run','--data-dir',str(data),'--output-dir',str(fresh)],check=True,capture_output=True)
    baseline_recheck_seconds=time.perf_counter()-tick
    assert old.read_json(fresh/'protocol.json')==protocol
    for filename in ['predictions.csv','per_user.csv','metrics.json']:
        assert (fresh/filename).read_bytes()==(MAIN/'baseline'/filename).read_bytes(), 'Baseline replay differs: '+filename
    cases=old.read_jsonl(MAIN/'cases.jsonl'); ablcases=old.read_jsonl(ABL/'cases.jsonl')
    assert [c['user_id'] for c in cases]==protocol['users']==[c['user_id'] for c in ablcases]
    features=old.read_json(MAIN/'candidate_features.json')
    methods={}; predictions={}; per=[]; profile_info={}; failures={}
    with (MAIN/'baseline/predictions.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):predictions.setdefault(r['method'],{}).setdefault(r['user_id'],[]).append(r['ISIN'])
    for name in ['user_knn','statistical_risk','llm_risk','statistical_risk_2','llm_risk_2']:predictions[name]={}
    profiles={}
    for label,folder,cc in [('main7',MAIN,cases),('ablation2',ABL,ablcases)]:
        responses=old.read_jsonl(folder/'responses.jsonl'); prompts=old.read_jsonl(folder/'prompts.jsonl')
        assert len(responses)==100 and len({r['user_id'] for r in responses})==100
        byuid={r['user_id']:r for r in responses}; pmap={r['user_id']:r for r in prompts}
        assert set(byuid)==set(protocol['users'])==set(pmap)
        settings=hashlib.sha256(json.dumps(old.read_json(folder/'model.json'),sort_keys=True).encode()).hexdigest()
        failures[label]=[]; profiles[label]={}; nonuniform=0; rawuniform=0
        for c in cc:
            uid=c['user_id']; row=byuid[uid]; prompt=old.make_prompt(c['purchases'])
            assert row['prompt']==pmap[uid]['prompt']==prompt
            assert row['prompt_sha256']==hashlib.sha256(prompt.encode()).hexdigest()
            assert row['settings_sha256']==settings and row['protocol_hash']==protocol['protocol_hash']
            try:
                if 'error' in row:raise ValueError(row['error'])
                pp=old.validate_profile(row['response']['text'],c['purchases'])
                raw=json.loads(row['response']['text'])['profile']
                rawuniform+=int(max(abs(v-1/3) for triple in raw for v in triple)<.001)
            except (ValueError,TypeError,KeyError) as e:
                pp=c['statistical_profile'];failures[label].append({'user_id':uid,'error':str(e)})
            profiles[label][uid]=pp
            active=range(7) if label=='main7' else ACTIVE
            nonuniform+=int(max(abs(v-1/3) for j in active for v in pp[j])>=.001)
            if label=='main7':
                predictions['user_knn'][uid]=c['candidate_ids'][:10]
                predictions['statistical_risk'][uid]=score_candidates(c['candidate_ids'],statistical_profile(c['purchases']),features)
                predictions['llm_risk'][uid]=score_candidates(c['candidate_ids'],pp,features)
            else:
                predictions['statistical_risk_2'][uid]=rank2(c['candidate_ids'],statistical_profile(c['purchases']),features)
                predictions['llm_risk_2'][uid]=rank2(c['candidate_ids'],pp,features)
        profile_info[label]={'users':100,'effective_nonuniform_profiles':nonuniform,'raw_near_uniform_profiles':rawuniform,
            'valid_outputs':100-len(failures[label]),'repairs':0,'fallbacks':len(failures[label]),
            'generation_seconds':sum(r.get('response',{}).get('seconds',0) for r in responses),
            'input_tokens':sum(r.get('response',{}).get('input_tokens',0) for r in responses),
            'output_tokens':sum(r.get('response',{}).get('output_tokens',0) for r in responses)}
    for a,b in zip(cases,ablcases):
        assert a['candidate_ids']==b['candidate_ids'] and mask(a['purchases'])==b['purchases']
        assert all(all(x is None for x in p['bands'][2:]) for p in b['purchases'])
    errors=[]; total_truth=0; candidate_hits=0; cases_summary=[]
    for i,c in enumerate(cases,1):
        uid=c['user_id']; relevant=truth.get(uid,set()) & set(assets)
        total_truth+=len(relevant);candidate_hits+=len(relevant & set(c['candidate_ids']))
        for name,pr in predictions.items():
            ranking=pr[uid]; starter.validate_ranking(ranking,assets)
            if name in ['user_knn','statistical_risk','llm_risk','statistical_risk_2','llm_risk_2']:
                starter.validate_ranking(ranking,c['candidate_ids'])
            value=independent_ndcg(ranking,relevant)
            assert abs(value-starter.ndcg10(ranking,relevant))<1e-12
            per.append({'method':name,'user_id':uid,'relevant_count':len(relevant),'ndcg_at_10':value})
        if relevant:
            cases_summary.append({'cohort_index':i,'future_assets':len(relevant),'candidate_hits':len(relevant & set(c['candidate_ids'])),
                'candidate_count':len(c['candidate_ids']),
                'scores':{n:independent_ndcg(p[uid],relevant) for n,p in predictions.items()}})
    for name in predictions:methods[name]=starter.aggregate([r for r in per if r['method']==name])
    oldmetrics=old.read_json(MAIN/'metrics.json')['methods']
    for n in oldmetrics:
        assert abs(methods[n]['ndcg_at_10']-oldmetrics[n]['ndcg_at_10'])<1e-12
    differences={}
    for a,b in [('llm_risk','statistical_risk'),('llm_risk_2','statistical_risk_2'),('llm_risk','llm_risk_2'),('statistical_risk','statistical_risk_2')]:
        va=[r['ndcg_at_10'] for r in per if r['method']==a];vb=[r['ndcg_at_10'] for r in per if r['method']==b]
        differences[a+' minus '+b]=paired(va,vb)
    for n in ['llm_risk','llm_risk_2','statistical_risk','statistical_risk_2']:
        profile_info.setdefault(n,{})['same_top10_as_knn']=sum(predictions[n][u]==predictions['user_knn'][u] for u in protocol['users'])
    result={'development_only':True,'methods':methods,'profile_diagnostics':profile_info,'failures':failures,
        'paired':differences,'candidate_recall_micro':candidate_hits/total_truth,'candidate_hits':candidate_hits,
        'total_truth':total_truth,'failure_cases':cases_summary,'reused_main_source_commit':old.read_json(ROOT/'identity.json')['experiment_commit'],
        'all_900_user_method_rows_independently_recomputed':True,'protocol_hash':protocol['protocol_hash'],
        'analysis_seconds':time.perf_counter()-started,'baseline_recheck_seconds':baseline_recheck_seconds}
    dump(OUT/'results.json',result)
    old.write_jsonl(OUT/'profiles.jsonl',[{'variant':v,'user_id':u,'profile':p} for v,ps in profiles.items() for u,p in ps.items()])
    old.write_jsonl(OUT/'predictions.jsonl',[{'method':n,'user_id':u,'ranked_ids':ids} for n,pp in predictions.items() for u,ids in pp.items()])
    with (OUT/'per_user.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    dump(OUT/'verification.json',{'status':'pass','performed_by':'Codex automated independent audit',
        'rows':len(per),'ranked_ids':len(per)*10,'source_hashes':'pass','cohort_and_candidates_fixed':'pass',
        'masked_inputs':'pass','prompt_and_model_binding':'pass','independent_ndcg':'pass',
        'student_verification':'Prior student confirmation applies to the reused HW2 audit, not a claim of personal verification of new HW3 results.'})
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','infer','analyze']);p.add_argument('--data-dir',type=Path,default=ROOT.parents[1]/'hw 8/data/FAR-Trans');a=p.parse_args()
    if a.stage=='prepare':prepare(a.data_dir)
    elif a.stage=='infer':infer()
    else:analyze(a.data_dir)
