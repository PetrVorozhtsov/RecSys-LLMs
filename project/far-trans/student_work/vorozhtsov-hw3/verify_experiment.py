"""Read-only HW3 audit and worksheet. Running this script does not certify who ran it.

Writes only to a new validation directory; never reruns inference or overwrites
the measured experiment, original report, or existing verification evidence.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform, subprocess, sys, time, traceback
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone, date
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MSK=timezone(timedelta(hours=3))
def now():return datetime.now(MSK).isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p,normalized=False):
    b=Path(p).read_bytes()
    return hashlib.sha256(b.replace(b'\r\n',b'\n') if normalized else b).hexdigest()
def csvrows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(condition,message):
    if not condition:raise AssertionError(message)
def close(a,b,tol=1e-12):return abs(a-b)<=tol
def ndcg(ids,truth):
    if not truth:return 0.
    return sum(int(a in truth)/math.log2(i+2) for i,a in enumerate(ids[:10]))/sum(1/math.log2(i+2) for i in range(min(10,len(truth))))
def stat(purchases):
    sums=[[0.,0.,0.] for _ in range(7)]
    for p in purchases:
        weight=math.exp2(-p['age_days']/90)
        for j,b in enumerate(p['bands']):
            if b is not None:sums[j][b]+=weight
    return [[v/sum(row) for v in row] if sum(row) else [1/3]*3 for row in sums]
def rerank(ids,profile,features,active):
    normalized=[[v/sum(row) for v in row] for row in profile]
    values=[]
    for i,a in enumerate(ids):
        bands=features.get(a,{}).get('bands',[None]*7)
        risk=sum(1/3 if bands[j] is None else normalized[j][bands[j]] for j in active)/len(active)
        values.append((.75*(1-i/(len(ids)-1))+.25*risk,i,a))
    return [a for _,_,a in sorted(values,key=lambda v:(-v[0],v[1]))[:10]]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=ROOT.parents[1]/'hw 8/data/FAR-Trans')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'validation'/datetime.now(MSK).strftime('run_%Y%m%d_%H%M%S'))
    args=parser.parse_args();out=args.output_dir.resolve()
    require(out!=ROOT and out not in [ROOT/'outputs',ROOT/'submission'],'Choose a new validation directory')
    out.mkdir(parents=True,exist_ok=False)
    data=args.data_dir.resolve();main7=ROOT/'outputs/main7';abl=ROOT/'outputs/ablation2';hw=ROOT/'outputs/hw3'
    checks=[]; state={};started=now();started_clock=time.perf_counter()
    log=(out/'execution.log').open('w',encoding='utf-8',buffering=1)
    def say(s):print(s,flush=True);log.write(s+'\n')
    def check(code,title,procedure,fn):
        start=now();tick=time.perf_counter();say(f'{start} START {code} {title}')
        try:evidence=fn();status='PASS';error=None
        except Exception as e:
            status='FAIL';error=f'{type(e).__name__}: {e}';evidence={'traceback':traceback.format_exc()}
        entry={'id':code,'title':title,'procedure':procedure,'started_msk':start,'finished_msk':now(),'seconds':time.perf_counter()-tick,'status':status,'evidence':evidence,'error':error}
        checks.append(entry);say(f'{entry["finished_msk"]} {status} {code} {json.dumps(evidence,ensure_ascii=False)}')
        with (out/'checks.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        if status=='FAIL':raise RuntimeError(f'{code}: {error}')
    tracked=[p for p in ROOT.rglob('*') if p.is_file() and ('outputs' in p.relative_to(ROOT).parts or p.relative_to(ROOT).as_posix() in ['submission/vorozhtsov_petr_session3_report.pdf','results_summary.json','study_plan.json','source_manifest.json'])]
    before={str(p.relative_to(ROOT)):sha(p) for p in tracked}
    state['protocol']=protocol=read(main7/'protocol.json');users=protocol['users'];cutoff=protocol['cutoff'];end=protocol['end_exclusive']
    cases=lines(main7/'cases.jsonl');abcases=lines(abl/'cases.jsonl');features=read(main7/'candidate_features.json')
    results=read(hw/'results.json');predrows=lines(hw/'predictions.jsonl');per=csvrows(hw/'per_user.csv')
    def c01():
        h=hashlib.sha256(json.dumps({k:v for k,v in protocol.items() if k!='protocol_hash'},sort_keys=True).encode()).hexdigest()
        require(h==protocol['protocol_hash'],'Protocol content hash differs')
        require(read(abl/'protocol.json')==protocol,'Main and ablation protocol differ')
        source={n:sha(data/n) for n in protocol['source_sha256']};require(source==protocol['source_sha256'],'Raw CSV hashes differ')
        code=read(ROOT/'source_manifest.json')
        for n,d in code.items():require(sha(ROOT/n,True)==d,'Code hash differs: '+n)
        frozen=read(ROOT/'study_plan.json')['source_files']
        for n,d in frozen.items():require(sha(main7/n)==d,'Frozen main artifact differs: '+n)
        return {'protocol_hash':h,'raw_CSV_files':len(source),'original_source_files':len(code),'frozen_main_files':len(frozen),'CSV_sha256':source,'verifier_sha256':sha(Path(__file__))}
    def c02():
        def latest(filename,key):
            out={}
            for r in csvrows(data/filename):
                if r['timestamp'][:10]<cutoff and (r[key] not in out or r['timestamp']>out[r[key]]['timestamp']):out[r[key]]=r
            return out
        assets=latest('asset_information.csv','ISIN');profiles=latest('customer_information.csv','customerID')
        prices=csvrows(data/'close_prices.csv');priced={r['ISIN'] for r in prices if r['timestamp'][:10]<cutoff and float(r['closePrice'])>0}
        eligible=set(assets)&priced;require(sorted(eligible)==protocol['eligible_assets'],'Eligible universe differs')
        seen=set();history=defaultdict(Counter);truth=defaultdict(set);retained=[];counts=Counter()
        for r in csvrows(data/'transactions.csv'):
            key=tuple(sorted(r.items()))
            if key in seen:counts['exact_duplicates']+=1;continue
            seen.add(key)
            if int(r['transactionID'])<0:counts['initial_positions']+=1;continue
            if r['transactionType']!='Buy' or r['ISIN'] not in eligible:continue
            day=r['timestamp'][:10]
            if day<cutoff:history[r['customerID']][r['ISIN']]+=1;retained.append(r)
            elif day<end:truth[r['customerID']].add(r['ISIN'])
        selection=sorted((u for u in profiles if history[u]),key=lambda u:(hashlib.sha256(('42:'+u).encode()).hexdigest(),u))[:100]
        require(selection==users,'Past-only deterministic cohort differs')
        state.update(eligible=eligible,truth=truth,history=history,past_buys=retained,prices=prices)
        return {'cohort':len(users),'eligible_assets':len(eligible),'future_buyers':sum(bool(truth[u]) for u in users),'empty_truth':sum(not truth[u] for u in users),'future_user_asset_pairs':sum(len(truth[u]) for u in users),'window':[cutoff,end],'excluded_rows':dict(counts),'selection_uses_future_labels':False}
    def c03():
        grouped=defaultdict(list)
        for r in state['past_buys']:grouped[r['customerID']].append(r)
        histories=0
        require([c['user_id'] for c in cases]==users==[c['user_id'] for c in abcases],'Case cohort/order differs')
        for c in cases:
            actual=sorted(grouped[c['user_id']],key=lambda r:(r['timestamp'][:10],int(r['transactionID']),r['ISIN']))[-40:]
            require(len(actual)==len(c['purchases']),'History length differs')
            for r,p in zip(actual,c['purchases']):
                require((r['ISIN'],r['transactionID'],r['timestamp'][:10])==(p['isin'],p['transaction_id'],p['date']),'Purchase not found in correct raw history')
                require(p['date']<cutoff and p['age_days']==(date.fromisoformat(cutoff)-date.fromisoformat(p['date'])).days,'Future or incorrect age')
                require(len(p['bands'])==7 and all(b is None or (type(b) is int and b in [0,1,2]) for b in p['bands']),'Bad bands')
                histories+=1
        return {'users':100,'historical_purchase_records':histories,'max_history':max(len(c['purchases']) for c in cases),'future_input_records':0}
    def c04():
        sys.path.insert(0,str(ROOT/'legacy'));from risk_features import RiskStore
        store=RiskStore(data);fresh=store.features(cutoff)
        require(fresh==features,'Cutoff features differ from raw-price recomputation')
        for a,f in features.items():
            require(f['metadata_date']<cutoff,'Future asset metadata')
            require(f['last_price_date'] is None or f['last_price_date']<cutoff,'Future close')
            require(f['window_end']==cutoff,'Feature window end differs')
        for c in cases:require(store.purchase_context(c['user_id'],cutoff,40)==c['purchases'],'Historical as-of bands differ')
        return {'candidate_feature_records':len(features),'user_histories_rebuilt_from_CSV':100,'same_feature_implementation_used':True,'scope':'Full pipeline replay from raw prices/metadata; independent drawdown arithmetic is check V13'}
    def c05():
        sys.path.insert(0,str(ROOT/'legacy'));from risk_method import build_candidates
        pop=Counter(a for h in state['history'].values() for a in h)
        counts=[]
        for a,b in zip(cases,abcases):
            pool=a['candidate_ids'];require(10<=len(pool)<=50 and len(pool)==len(set(pool)) and set(pool)<=state['eligible'],'Invalid full pool')
            require(pool==b['candidate_ids'],'Ablation candidate pool/order changed')
            require(build_candidates(a['user_id'],state['history'],pop,state['eligible'])==pool,'kNN retrieval replay differs')
            require(a['user_knn']==pool[:10],'Initial-order control differs');counts.append(len(pool))
        return {'frozen_pairs':100,'min_pool':min(counts),'max_pool':max(counts),'total_candidate_slots':sum(counts),'neighbors':50,'complete_pools_not_only_Top10_checked':True}
    def c06():
        records=0
        for a,b in zip(cases,abcases):
            require(len(a['purchases'])==len(b['purchases']),'Ablation history length changed')
            for p,q in zip(a['purchases'],b['purchases']):
                require({k:v for k,v in p.items() if k!='bands'}=={k:v for k,v in q.items() if k!='bands'},'Ablation identity/date/age changed')
                require(q['bands']==p['bands'][:2]+[None]*5,'Ablation masking differs');records+=1
        return {'user_pairs':100,'purchase_pairs':records,'active_dimensions':[0,1],'inactive_dimensions':[2,3,4,5,6],'total_risk_weight':.25,'normalization_note':'Average over 7 or 2 active dimensions; per-dimension weights differ'}
    def c07():
        sys.path.insert(0,str(ROOT/'legacy'));from run_experiment import make_prompt,validate_profile
        models=[read(main7/'model.json'),read(abl/'model.json')];keys=['model_sha256','runtime_commit','quantization','temperature','seed','top_k','top_p','repeat_penalty','thinking','context_limit','max_new_tokens','grammar']
        for k in keys:require(models[0][k]==models[1][k],'Changed model setting '+k)
        effective={};summary={}
        for label,folder,cc,model in [('main7',main7,cases,models[0]),('ablation2',abl,abcases,models[1])]:
            prompts=lines(folder/'prompts.jsonl');responses=lines(folder/'responses.jsonl');pm={r['user_id']:r for r in prompts};rm={r['user_id']:r for r in responses}
            require(len(prompts)==len(responses)==len(pm)==len(rm)==100 and set(pm)==set(rm)==set(users),'Incomplete/duplicate prompts/responses')
            digest=hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest();valid=0;bad=0;repairs=0;finish=Counter()
            for c in cc:
                u=c['user_id'];p=pm[u];r=rm[u];expected=make_prompt(c['purchases'])
                require(p['prompt']==r['prompt']==expected,'Prompt text differs');require(p['prompt_sha256']==r['prompt_sha256']==hashlib.sha256(expected.encode()).hexdigest(),'Prompt hash differs')
                require(r['protocol_hash']==p['protocol_hash']==protocol['protocol_hash'] and r['settings_sha256']==digest,'Response binding differs')
                # Check raw recorded decoding, not just its metadata hash.
                if 'response' in r:
                    settings=r['response']['generation_settings'];finish[r['response']['finish_reason']]+=1
                    for k in ['temperature','seed','top_k','top_p','repeat_penalty']:require(settings[k]==model[k],'Raw generation setting differs: '+k)
                    require(settings['max_tokens']==model['max_new_tokens'] and settings['chat_template_kwargs']=={'enable_thinking':False} and settings['response_format']['json_schema']['schema']==model['grammar']['schema'],'Raw schema/token/thinking settings differ')
                    require(settings['cache_prompt'] is False,'Unexpected inference cache setting')
                try:
                    if 'error' in r:raise ValueError(r['error'])
                    pp=validate_profile(r['response']['text'],c['purchases']);valid+=1
                except (ValueError,TypeError,KeyError):pp=stat(c['purchases']);bad+=1
                effective[label,c['user_id']]=pp
            expected=results['profile_diagnostics'][label]
            require((valid,bad)==(expected['valid_outputs'],expected['fallbacks']),'Validity/fallback count differs')
            require(finish==Counter({'stop':100}),'Unexpected truncated/incomplete outputs')
            summary[label]={'prompts':len(prompts),'responses':len(responses),'valid':valid,'fallbacks':bad,'repairs':repairs,'finish_reasons':dict(finish)}
        saved={(r['variant'],r['user_id']):r['profile'] for r in lines(hw/'profiles.jsonl')}
        require(set(saved)==set(effective) and len(lines(hw/'profiles.jsonl'))==200,'Saved profile keys differ')
        require(all(all(close(x,y) for rowa,rowb in zip(p,saved[k]) for x,y in zip(rowa,rowb)) for k,p in effective.items()),'Saved effective profiles differ')
        state['profiles']=effective
        return {'fixed_model_settings':len(keys),'model_sha256':models[0]['model_sha256'],'variants':summary,'new_inference_calls_in_this_verification':0}
    def c08():
        pred={};oldrows=csvrows(main7/'predictions.csv');groups=defaultdict(list)
        for r in oldrows:groups[r['method'],r['user_id']].append(r)
        for r in predrows:
            key=(r['method'],r['user_id']);require(key not in pred,'Duplicate prediction key');pred[key]=r['ranked_ids']
        methods=set(results['methods']);require(set(pred)=={(m,u) for m in methods for u in users},'Prediction grid differs')
        errors=[]
        for (m,u),ids in pred.items():
            require(len(ids)==10 and len(set(ids))==10 and all(type(a) is str for a in ids) and set(ids)<=state['eligible'],'Invalid Top10')
            if (m,u) in groups:
                rr=sorted(groups[m,u],key=lambda r:int(r['rank']));require([int(r['rank']) for r in rr]==list(range(1,11)),'Old CSV rank numbering differs')
                require(ids==[r['ISIN'] for r in rr],'Original seven-method predictions changed')
        for a,b in zip(cases,abcases):
            u=a['user_id'];pool=a['candidate_ids']
            for m,expected in [('user_knn',pool[:10]),('statistical_risk',rerank(pool,stat(a['purchases']),features,range(7))),('llm_risk',rerank(pool,state['profiles']['main7',u],features,range(7))),('statistical_risk_2',rerank(pool,stat(b['purchases']),features,range(2))),('llm_risk_2',rerank(pool,state['profiles']['ablation2',u],features,range(2)))]:
                require(set(pred[m,u])<=set(pool) and pred[m,u]==expected,'Independent scorer differs: '+m)
        state['pred']=pred
        return {'method_user_pairs':len(pred),'ranked_ID_slots':sum(map(len,pred.values())),'independent_custom_rankings':500,'original_rankings_compared':len(groups)}
    def c09():
        saved={};maximum=0.;values={}
        require(len(per)==900,'Wrong per_user.csv row count')
        for r in per:
            k=r['method'],r['user_id'];require(k not in saved,'Duplicate metric row');saved[k]=r
        require(set(saved)==set(state['pred']),'Metric/prediction keys differ')
        for k,ids in state['pred'].items():
            truth=state['truth'][k[1]];v=ndcg(ids,truth);values[k]=v
            require(int(saved[k]['relevant_count'])==len(truth),'Wrong relevant_count')
            error=abs(v-float(saved[k]['ndcg_at_10']));maximum=max(maximum,error);require(error<1e-12,'Stored score differs')
            require(truth or v==0,'Empty truth nonzero')
        state['values']=values
        return {'independently_recomputed_scores':900,'max_absolute_error':maximum,'tolerance':1e-12,'raw_labels_loader':'Separate CSV scan, not starter.load_data','empty_truth_scores':89*9}
    def c10():
        summaries={};maximum=0.
        for m in results['methods']:
            vals=[state['values'][m,u] for u in users];nonempty=[state['values'][m,u] for u in users if state['truth'][u]]
            agg={'users':100,'nonempty_truth_users':len(nonempty),'empty_truth_users':100-len(nonempty),'ndcg_at_10':sum(vals)/100,'ndcg_at_10_nonempty':sum(nonempty)/len(nonempty)}
            for target in [results,read(ROOT/'results_summary.json')]:
                for k,v in agg.items():
                    err=abs(v-target['methods'][m][k]);maximum=max(maximum,err);require(err<1e-12,'Aggregate differs '+m+' '+k)
            summaries[m]={'all':agg['ndcg_at_10'],'nonempty':agg['ndcg_at_10_nonempty']}
        delta=[state['values']['statistical_risk_2',u]-state['values']['statistical_risk',u] for u in users]
        counts={'improved':sum(v>1e-12 for v in delta),'worse':sum(v< -1e-12 for v in delta),'ties':sum(abs(v)<=1e-12 for v in delta)}
        require(counts=={'improved':4,'worse':0,'ties':96},'Ablation paired conclusion differs')
        return {'methods':summaries,'max_aggregate_error':maximum,'statistical_two_minus_seven':{'mean_delta':sum(delta)/100,**counts}}
    def c11():
        hits=sum(len(state['truth'][c['user_id']]&set(c['candidate_ids'])) for c in cases);total=sum(len(state['truth'][u]) for u in users)
        require((hits,total)==(results['candidate_hits'],results['total_truth']),'Coverage counts differ')
        require(close(hits/total,results['candidate_recall_micro']),'Coverage fraction differs')
        return {'future_user_asset_pairs':total,'retrieved_pairs':hits,'missed_pairs':total-hits,'micro_recall':hits/total,'interpretation':'Coverage of the whole candidate pools, not Top10 recall'}
    def c12():
        summary={}
        for label,m,active in [('main7','llm_risk',range(7)),('ablation2','llm_risk_2',range(2))]:
            eps=max(abs(v-1/3) for u in users for j in active for v in state['profiles'][label,u][j])
            equal=sum(state['pred'][m,u]==state['pred']['user_knn',u] for u in users)
            require(equal==100 and eps<.001,'Uniform-profile / kNN conclusion differs')
            require(.5*eps<.75/49,'Risk perturbation could exceed smallest prior gap')
            summary[label]={'same_Top10_as_kNN':equal,'max_probability_distance_from_uniform':eps,'max_pairwise_risk_perturbation_bound':.5*eps,'smallest_prior_gap_for_50':.75/49}
        return summary
    def c13():
        audit=read(main7/'transaction_audit.json');day=audit['date'];isin=audit['isin'];start=(date.fromisoformat(day)-timedelta(days=90)).isoformat()
        raw={r['timestamp'][:10]:float(r['closePrice']) for r in state['prices'] if r['ISIN']==isin and start<=r['timestamp'][:10]<day and float(r['closePrice'])>0}
        observations=sorted(raw.items());peak=0.;maximum=-1.;pair=None
        for d,p in observations:
            if p>peak:peak=p;peakdate=d
            dd=1-p/peak
            if dd>maximum:maximum=dd;pair={'peak_date':peakdate,'peak_price':peak,'trough_date':d,'trough_price':p}
        require(close(maximum,audit['max_drawdown_check']['value']),'Raw-price drawdown differs')
        require(observations==[(r['date'],r['close']) for r in audit['observations']],'Price worksheet differs')
        case=cases[38];u=case['user_id'];truth=state['truth'][u];require(len(truth)==1,'Example must have one relevant asset');asset=next(iter(truth))
        ranks={m:state['pred'][m,u].index(asset)+1 for m in ['user_knn','llm_risk','llm_risk_2','statistical_risk','statistical_risk_2']}
        require(ranks=={'user_knn':3,'llm_risk':3,'llm_risk_2':3,'statistical_risk':4,'statistical_risk_2':1},'Hand-worked example ranks differ')
        example={'cohort_index':39,'user_id':u,'relevant_asset':asset,'IDCG':1.,'ranks':ranks,'ndcg':{m:1/math.log2(rank+1) for m,rank in ranks.items()}}
        state['manual']={'ndcg_example':example,'drawdown_example':{'asof':day,'asset':isin,'prices':len(observations),'drawdown':maximum,'drawdown_percent':100*maximum,**pair}}
        return state['manual']
    def c14():
        commands=[([sys.executable,'-m','unittest','test_hw3','-v'],ROOT,5),([sys.executable,'-m','unittest','test_risk','test_experiment','-v'],ROOT/'legacy',16),([sys.executable,'-m','unittest','discover','-s','vendor','-p','test_*.py','-v'],ROOT/'legacy',58)]
        suites=[]
        for i,(command,cwd,expected) in enumerate(commands,1):
            tick=time.perf_counter();run=subprocess.run(command,cwd=cwd,encoding='utf-8',capture_output=True)
            (out/f'test_suite_{i}.log').write_text('COMMAND '+subprocess.list2cmdline(command)+'\nCWD '+str(cwd)+'\n'+run.stdout+run.stderr,encoding='utf-8')
            require(run.returncode==0 and f'Ran {expected} tests' in run.stderr,'Tests failed or count changed')
            suites.append({'command':command,'cwd':str(cwd),'tests':expected,'exit_code':run.returncode,'seconds':time.perf_counter()-tick,'log':f'test_suite_{i}.log'})
        return {'total_tests':sum(s['tests'] for s in suites),'suites':suites}
    def c15():
        after={str(p.relative_to(ROOT)):sha(p) for p in tracked};require(after==before,'Audit changed measured evidence')
        metadata={}
        for label,folder in [('main7',main7),('ablation2',abl)]:
            timing=read(folder/'timings.json');calls=sum(x['new_calls'] for x in timing['inference_invocations']);require(calls==100,'Original call provenance count differs')
            metadata[label]={'original_genuine_calls':calls,'provenance':'Reused HW2' if label=='main7' else 'Fresh HW3 ablation, completed before this audit'}
        return {'measured_files_unchanged':len(before),'report_sha256':sha(ROOT/'submission/vorozhtsov_petr_session3_report.pdf'),'original_inference_provenance':metadata,'new_inference_calls_during_audit':0}
    jobs=[
        ('V01','Хеши данных исходного кода и протокола','Пересчитать SHA256 четырёх CSV, полного протокола, исходного кода и семи замороженных файлов HW2.',c01),
        ('V02','Независимое восстановление выборки и будущих покупок','Прочитать сырые CSV отдельным загрузчиком, применить cutoff, eligibility, удаление дублей и исходных позиций. Выбрать 100 пользователей только по прошлому.',c02),
        ('V03','Временные границы историй','Найти каждую сохранённую покупку в сырых данных, проверить последние 40 событий, даты, возраст и семь полос риска.',c03),
        ('V04','Пересчёт ценовых признаков','Повторить проектный расчёт признаков и всех исторических полос из сырых цен и метаданных. Сопоставить со снимками.',c04),
        ('V05','Полные списки кандидатов','Повторить user-kNN по восстановленной истории и проверить каждый кандидат и порядок во всех 100 парах.',c05),
        ('V06','Изоляция абляции','Проверить сохранение событий и первых двух полос и маскирование остальных пяти без изменения кандидатов.',c06),
        ('V07','Промпты настройки и ответы модели','Проверить 200 входов и ответов, их хеши, реальные параметры генерации, завершение, вероятности и fallback.',c07),
        ('V08','Сохранённые рекомендации','Сопоставить 900 списков с исходными CSV и пересчитать 500 пользовательских списков по отдельной формуле.',c08),
        ('V09','Независимый расчёт всех nDCG','Восстановить метки из CSV и пересчитать бинарный DCG и IDCG для всех 900 сохранённых строк без перезаписи.',c09),
        ('V10','Средние метрики и парный вывод','Пересчитать оба средних для девяти методов, число пустых меток и улучшения статистической абляции.',c10),
        ('V11','Покрытие кандидатов','Посчитать попадания будущих покупок в полные пулы, отдельно от попаданий в Top10.',c11),
        ('V12','Проверка содержательного вывода о LLM','Сопоставить все LLM Top10 с kNN и проверить численную границу влияния равномерных профилей.',c12),
        ('V13','Конкретные численные примеры','Проверить ранги одного реального пользователя и максимальную просадку по отдельному проходу сырых цен.',c13),
        ('V14','Повторный запуск тестов','Выполнить три набора тестов с записью команд, stderr, exit code и времени.',c14),
        ('V15','Сохранность доказательств и исполнители','Проверить неизменность всех исходных результатов и PDF; отделить прежние вызовы модели от текущего аудита.',c15)]
    failure=None
    try:
        for job in jobs:check(*job)
    except Exception as e:failure=str(e)
    journal={'schema_version':1,'started_msk':started,'finished_msk':now(),'seconds':time.perf_counter()-started_clock,'status':'FAIL' if failure else 'PASS','executor_of_this_recorded_run':'Automated Python script; initiator not inferred','student_personal_execution_of_this_new_run':'Not established by this script or this record','previous_student_confirmation':'Student confirmed personal repetition of HW2 and HW3 checks in the project chat; this script does not authenticate the initiator of a particular run','command':subprocess.list2cmdline([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]]),'python':sys.version,'platform':platform.platform(),'output_directory':str(out),'checks':checks,'failure':failure,'manual_examples':state.get('manual'),'unchanged_input_hashes':before}
    (out/'validation_journal.json').write_text(json.dumps(journal,ensure_ascii=False,indent=2),encoding='utf-8')
    if state.get('manual'):
        e=state['manual']['ndcg_example'];d=state['manual']['drawdown_example']
        worksheet=(f'ЛИСТ ЛИЧНОЙ СВЕРКИ HW3\n\nАвтоматический аудит подготовил Codex. Самостоятельный запуск и просмотр студентом этим файлом не подтверждаются.\n\n'
            f'1. Пользователь №39: {e["user_id"]}. Единственный релевантный актив: {e["relevant_asset"]}.\n'
            'LLM7, LLM2 и kNN: ранг 3; вектор [0,0,1,0,0,0,0,0,0,0]. DCG=1/log2(4)=0.5; IDCG=1; nDCG=0.5000.\n'
            'Stat7: ранг 4; DCG=1/log2(5)=0.430676558073; nDCG=0.4307.\n'
            'Stat2: ранг 1; DCG=1/log2(2)=1; nDCG=1.0000.\n'
            'Сверь сохранённый Top10, место актива и расчёт на калькуляторе или в Python. Запиши своими словами, почему IDCG равен 1.\n'
            f'2. Ценовой пример: пик {d["peak_price"]} EUR ({d["peak_date"]}), последующий минимум {d["trough_price"]} EUR ({d["trough_date"]}).\n'
            f'Просадка = (1 - 8.72/9.80)*100 = {d["drawdown_percent"]:.12f}%. Почему важен порядок дат?\n'
            '3. Запусти run_personal_check.ps1, открой свой validation_journal.json и три test_suite_*.log.\n'
            'Ожидается: 15 PASS, 900 оценок, 9000 позиций, 79 тестов, 100 пар абляции, покрытие 16/18.\n\n'
            'Заполни только после действий:\nДата и время личного запуска: __________________\nПапка собственного прогона: __________________\nМой расчёт и объяснение nDCG: __________________\nМой расчёт и объяснение просадки: __________________\nКакие логи я просмотрел: __________________\nСовпадения или найденные расхождения: __________________\n')
        (out/'personal_check_worksheet.txt').write_text(worksheet,encoding='utf-8')
    log.close();print(f'FINAL {journal["status"]}: {len(checks)} checks; {out}',flush=True)
    if failure:raise SystemExit(1)

if __name__=='__main__':main()
