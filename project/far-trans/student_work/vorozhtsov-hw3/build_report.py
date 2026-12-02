"""Build the five-page Session 3 paper draft from measured results."""
import json, html
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))
R=read('outputs/hw3/results.json'); I=read('identity.json')
S=getSampleStyleSheet(); BLUE=colors.HexColor('#163A56'); GOLD=colors.HexColor('#BB862B')
S.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=9.5,leading=12.4,spaceAfter=6))
S.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8,leading=10,spaceAfter=4))
S.add(ParagraphStyle(name='TitleCustom',fontName='Helvetica-Bold',fontSize=20,leading=23,textColor=BLUE,spaceAfter=12))
S.add(ParagraphStyle(name='HeadingCustom',fontName='Helvetica-Bold',fontSize=12,leading=15,textColor=BLUE,spaceBefore=9,spaceAfter=6))
story=[]
def p(t,style='BodyCustom'):story.append(Paragraph(t,S[style]))
def h(t):p(t,'HeadingCustom')
def table(rows,widths=None):
    values=[[Paragraph(str(v),S['SmallCustom']) for v in row] for row in rows]
    t=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),BLUE),('TEXTCOLOR',(0,0),(-1,0),colors.white),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F0F4F7'),colors.white]),('LINEBELOW',(0,0),(-1,0),1,GOLD)]))
    for cell in values[0]:cell.style=ParagraphStyle('th',parent=S['SmallCustom'],textColor=colors.white,fontName='Helvetica-Bold')
    story.append(t);story.append(Spacer(1,7))
def page():story.append(PageBreak())
def f(v):return f'{v:.4f}'
M=R['methods'];D=R['profile_diagnostics'];P=R['paired']

p('When More Risk Features Do Not Help:<br/>A Controlled LLM-Encoder Ablation','TitleCustom')
p('FAR-Trans | Session 3 / Homework 3 | Development study | 2 December 2026','SmallCustom')
p(html.escape(I['name'])+' | '+html.escape(I['team'])+' | '+html.escape(I['email']),'SmallCustom')
p('Repository: github.com/PetrVorozhtsov/RecSys-LLMs<br/>Branch: hw9-risk-ablation<br/>Experiment source commit: '+I.get('hw3_experiment_commit','pending source commit'),'SmallCustom')
h('Abstract')
p('We test whether a small open-weight LLM encoding seven historical price-risk bands improves Top-10 purchase prediction over a recency-frequency profile built from the same input. We retain the frozen 100-user development cohort and four course baselines. The primary seven-feature comparison reuses 100 genuine HW2 model calls; a new ablation makes 100 calls after removing five risk dimensions from both history and scoring. Seven-feature LLM nDCG@10 is '+f(M['llm_risk']['ndcg_at_10'])+' versus '+f(M['statistical_risk']['ndcg_at_10'])+' for its statistical control. The two-feature LLM obtains '+f(M['llm_risk_2']['ndcg_at_10'])+'. Both LLM variants reproduce the user-kNN Top-10 for all 100 users. Format validity therefore does not establish useful risk encoding. The result is a reproducible negative finding for this model, prompt, schema, scorer and cohort; it is not an official benchmark or a general claim about LLMs.')
h('1. Introduction')
p('Our existing question is whether an LLM-derived investor profile improves ranking when the intervention is restricted to how the same purchase history is summarized. We continue the seven-feature Encoder design from Session 1 rather than switching to news RAG. The population is the deterministic warm-user FAR-Trans sample; the outcome is purchase-ranking nDCG@10; the matched comparator is an exponentially weighted statistical profile.')
p('The research contribution is a controlled comparison plus a feature-family ablation and a mechanistic failure analysis. For a recommendation-system developer, an unsupported complex component adds inference cost without demonstrated ranking value. The experiment informs that component choice. It does not measure investment suitability, returns or user acceptance.')
h('2. Related Work')
table([['Study','Connection and boundary'],['Sanz-Cruzado et al., FAR-Trans [1]','Public transactions and prices support reproducible financial recommendation; this teaching split is separate from the paper benchmark.'],['Zhou et al., language profiles [2]','An LLM can encode history into a profile. Their MovieLens natural-language encoder/decoder differs from our numeric risk distributions and fixed scorer.'],['Spadea & Seneviratne, FLARKO [3]','Structured financial histories motivate context control. Their knowledge-graph and alignment training are outside this small inference-only study.'],['Lyu et al., LLM-Rec [4]','Item-text enrichment motivates the supplied course Encoder comparator. It differs from our user-risk representation.']], [150,340])
p('Nearest conceptual prior work: history-to-profile encoding [2]. The narrow question here is whether seven measured risk-band dimensions add value relative to two under an identical retrieval/scoring pipeline, not whether language profiles universally work.','SmallCustom')
page()
h('3. Method')
p('<b>Data and time boundary.</b> Use the four public FAR-Trans CSVs [1]. Cutoff is 1 June 2021 exclusive for inputs; future Buy labels lie in [1 June, 1 July 2021). The cohort is fixed by the starter SHA256 seed-42 order among users with past purchases. All methods retain 100 users, including 89 with no future purchase; repeats are allowed. There are 767 eligible assets. Eligibility requires pre-cutoff metadata and a positive historical close. Exact duplicate rows and reconstructed initial positions are excluded. Metadata are taken strictly before the relevant date.')
p('<b>Seven risk measures.</b> From each [as-of minus 90 days, as-of) price window compute log-return volatility, maximum drawdown, downside RMS, worst five-interval return, current drawdown, fraction of prices in drawdown above 5%, and recent-minus-window volatility. Require 40 valid changes, no return crossing a gap above seven days, and a close at most seven days old. Missing/flat windows are unknown. Bands use same-category historical 33rd/67th percentiles; worst return is direction-reversed. Historical purchase bands use that purchase date, never the prediction-date price history.')
p('<b>Representation and matched control.</b> At most 40 chronological purchases are encoded as ages and seven band values (low/mid/high or unknown). The LLM sees no IDs, names, questionnaires or future labels. Each profile is seven probability triples. The statistical control sums weights 2<super>-age/90</super> within each band. Unknown dimensions are uniform for both methods. No model is trained.')
p('<b>Retrieval and scoring.</b> Binary purchase-cosine user-kNN excludes the target user and uses 50 neighbors. It yields at most 50 candidates; popularity fills only pools shorter than ten. All custom comparisons use the same frozen candidate IDs and order. The shared score is 0.75 times normalized kNN rank prior plus 0.25 times average profile probability of the candidate bands. Unknown candidate bands contribute 1/3; ties preserve prior order. Output is ten unique eligible candidate IDs.')
h('3.1 Focused ablation: seven features versus two')
p('Retain only volatility and maximum drawdown. Mask the other five historical band values to null before new inference; retain the identical prompt template, seven-triple JSON schema and decoding settings. Ignore the five inactive candidate dimensions during scoring. Average over two active dimensions, preserving total risk-block weight 0.25. Compute a separately matched two-feature statistical control. This intervention tests the extra feature family end-to-end; it does not isolate a single risk measure or independently attribute input and scoring effects. A no-risk user-kNN row is an additional removal control.')
p('The intervention was specified in the earlier study and frozen in study_plan.json before the new calls. No cohort, prompt or hyperparameter was selected using ablation labels or scores. Existing HW2 outcomes were already known, so all reported results are explicitly development results.')
h('3.2 Execution and reproducibility')
p('Qwen3-1.7B official GGUF Q8_0 [6], model revision 90862c4b9d2787eaed51d12237eafdfe7c5f6077; llama.cpp b12722, commit e6443bd7eb970d940b0669cd9ea0d82d91d620a1. Hardware: NVIDIA GTX 1650 4 GiB, Vulkan; context 4096, one slot, eight CPU threads. Greedy generation: temperature 0, top-k 1, top-p 1, seed 42, thinking off, 256 output tokens, shape/range JSON schema. The schema does not enforce semantic correctness. Invalid output falls back to the corresponding statistical profile and remains in evaluation; there is no semantic repair or quality-based retry.')
p('Full data hashes and protocol hash are saved, together with prompt/model hashes, raw outputs, tokens and timings. Main7 reuses HW2 calls; ablation2 is new local inference. No new training or feature-price preparation was required; frozen as-of features are reused. The four classical baselines are rerun from raw CSVs and checked against the preserved predictions. Automated verification independently recomputes 900 user-method scores and validates 9000 recommendation IDs.','SmallCustom')
page()
h('4. Experiments')
p('Primary metric: binary nDCG@10 macro-averaged over all 100 users, with empty truth zero. Secondary: mean over the 11 users with future purchases. The table includes all users and all declared fallbacks. Values are rounded only for display. Course reference methods retain their original eligible-universe ranking; frozen kNN candidates apply to the five custom methods.')
names={'popularity':'Popularity','cbf':'Categorical CBF','latest_buy':'Latest buy','latest_buy_or_sell':'Latest buy or sell','user_knn':'User-kNN / no risk','statistical_risk':'Statistical risk, 7 features','llm_risk':'LLM risk, 7 features (reused)','statistical_risk_2':'Statistical risk, 2 features','llm_risk_2':'LLM risk, 2 features (new)'}
table([['Method','Users / buyers','All-user nDCG','Nonempty nDCG']]+[[label,'100 / 11',f(M[n]['ndcg_at_10']),f(M[n]['ndcg_at_10_nonempty'])] for n,label in names.items()],[235,85,85,85])
main=P['llm_risk minus statistical_risk']; abl=P['llm_risk minus llm_risk_2']
p('Seven-feature LLM minus statistical control: '+f(main['mean_delta'])+'; '+str(main['improved'])+' users improve, '+str(main['ties'])+' tie, '+str(main['worse'])+' worsen. Paired 10,000-resample user-bootstrap interval: ['+f(main['bootstrap_percentile_95'][0])+', '+f(main['bootstrap_percentile_95'][1])+']. Seven-feature minus two-feature LLM: '+f(abl['mean_delta'])+'. Intervals are descriptive, with only 11 future buyers; no significance or causal advantage is claimed.')
h('4.1 Relevant supplied LLM comparison')
table([['Published course reference [5]','All 100','Nonempty 11'],['Original-text TF-IDF CBF','0.0235','0.2140'],['LLM-Rec-inspired asset Encoder','0.0254','0.2306']],[300,95,95])
p('These two rows are explicitly the instructor\'s published HW2 results, not new local inference and not our risk-Encoder outputs. They supply the relevant provided Encoder comparison and its proper matched control. They use the stated teaching cohort/window but a PyTorch bfloat16 backend and different representations. We do not pool them into the nine-method paired analysis or infer a causal advantage across implementations. The course Encoder is a teaching adaptation of [4], not a full reproduction.','SmallCustom')
h('4.2 Cost, validity and coverage')
table([['Execution scope','Main7 (reused HW2)','Ablation2 (new HW3)'],['Actual model calls','100','100'],['Generation seconds',f(D['main7']['generation_seconds']),f(D['ablation2']['generation_seconds'])],['Input / output tokens',str(D['main7']['input_tokens'])+' / '+str(D['main7']['output_tokens']),str(D['ablation2']['input_tokens'])+' / '+str(D['ablation2']['output_tokens'])],['Valid / fallback / repairs',f"{D['main7']['valid_outputs']} / {D['main7']['fallbacks']} / 0",f"{D['ablation2']['valid_outputs']} / {D['ablation2']['fallbacks']} / 0"]],[190,150,150])
p('Times are sums of request latencies including prompt processing and generation, excluding model load, data preparation and scoring. Sessions occurred on different dates; these are not cold end-to-end performance comparisons. Classical four-method replay including data loading took '+f(R['baseline_recheck_seconds'])+' s. No paid API was used; energy/hardware cost was not measured. Candidate recall is '+str(R['candidate_hits'])+'/'+str(R['total_truth'])+' = '+f(R['candidate_recall_micro'])+'. Scoring cannot recover purchases outside the frozen candidates.','SmallCustom')
page()
h('5. Discussion')
h('5.1 Failure analysis and interpretation')
p('Both LLM variants yield '+str(D['main7']['effective_nonuniform_profiles'])+' and '+str(D['ablation2']['effective_nonuniform_profiles'])+' nonuniform effective profiles respectively (threshold: maximum distance from 1/3 at least 0.001). Their Top-10 matches user-kNN for '+str(D['llm_risk']['same_top10_as_knn'])+'/100 and '+str(D['llm_risk_2']['same_top10_as_knn'])+'/100 users. Thus the measured LLM advantage over the statistical control is not evidence that the Encoder learned useful risk structure. Removing five features does not restore useful encoding in this tested configuration.')
p('<b>Mechanism.</b> A perfectly uniform profile contributes the same constant 0.25/3 to every candidate and cancels from ranking. If every effective probability is within epsilon of 1/3, the maximum pairwise risk-score perturbation is 0.5 epsilon. At epsilon=0.001 this is 0.0005, below the smallest adjacent rank-prior gap 0.75/49 = 0.015306 for pools of at most 50. Near-uniform outputs therefore cannot reorder candidates under this scorer. This is a mathematical consequence of the saved profiles; it does not identify why the model emitted them.')
selected=sorted(R['failure_cases'],key=lambda x:x['scores']['llm_risk']-x['scores']['statistical_risk'],reverse=True)[:3]
table([['Anonymous cohort case','Truth / in candidates','kNN = LLM7','Stat7','Stat2']]+[[str(c['cohort_index']),str(c['future_assets'])+' / '+str(c['candidate_hits']),f(c['scores']['llm_risk']),f(c['scores']['statistical_risk']),f(c['scores']['statistical_risk_2'])] for c in selected],[140,110,80,80,80])
p('Cases are identified by frozen cohort position rather than customer ID; all 11 labelled cases are in results.json. Missing risk bands reduce available information, and retrieval misses two of 18 user-asset labels. Eighty-nine empty-truth users dilute every all-user mean under the required zero convention; they are retained. The earlier unconstrained three-user format pilot had two invalid outputs, whereas the fixed schema solved structural validity without solving semantic collapse.')
h('5.2 Team discussion, contribution and limitations')
team=read('team_discussion.json') if (ROOT/'team_discussion.json').exists() else {'text':'No new HW3 team discussion was supplied. The prior documented team milestone used chronological evaluation, user-kNN and fixed candidate lists. The individual project keeps the risk-Encoder question. Whether to change prompting, model capacity or retrieval remains unresolved.'}
p(html.escape(team['text']))
p('The student established the earlier seven-feature question and requested continuity with it. Codex implemented and ran this ablation, independently recomputed metrics and drafted the report. Companion-work ideas inform controls, chronological context, coverage and fallback reporting only; no direct colleague-score comparison is made. The student previously reported personally repeating the HW2 checks, including the drawdown calculation (1 - 8.72/9.80) x 100 = 11.020408% and the nDCG example 1/log2(5) = 0.430677. That confirmation applies to the reused main evidence. New HW3 checks are attributed to Codex; personal repetition of the new ablation is not asserted.')
p('Limitations include one small development cohort, only 11 future buyers, one quantized model/backend, one greedy prompt with an explicit uniform-output example, and a strong kNN prior. Prompt anchoring and limited model capacity are hypotheses, not isolated causes. The two-feature intervention jointly removes input and scoring dimensions. No official final set was used. A next study should diagnose contrasting synthetic/earlier histories and a prompt without the literal uniform example before evaluating a frozen change on separate development data.')
h('6. AI Usage Disclosure')
p('OpenAI Codex desktop read requirements and primary sources, generated and tested code, executed local inference and audits, and drafted this paper. Qwen is the experimental model; pretrained weights and original bank data were not independently audited. The documented session export preserves visible coursework messages, generated code, tool calls and results while omitting internal instructions and private reasoning. Source hashes, saved outputs and runnable code accompany the PDF.','SmallCustom')
page()
h('References')
refs=[
'[1] J. Sanz-Cruzado, N. Droukas and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," Fin-RecSys Workshop at IJCAI, 2024. https://arxiv.org/abs/2407.08692. Dataset: https://doi.org/10.5525/gla.researchdata.1658 (CC BY 4.0).',
'[2] J. Zhou, Y. Dai and T. Joachims, "Language-Based User Profiles for Recommendation," LLM-IGS@WSDM workshop, 2024. https://arxiv.org/abs/2402.15623.',
'[3] F. Spadea and O. Seneviratne, "Aligning Language Models with Investor and Market Behavior for Financial Recommendations," 2025. https://arxiv.org/abs/2510.15993. DOI: 10.1145/3768292.3770399.',
'[4] H. Lyu et al., "LLM-Rec: Personalized Recommendation via Prompting Large Language Models," 2024 revision. https://arxiv.org/abs/2307.15780.',
'[5] S. Jin, "Homework 3: Test Your Project Idea," FAR-Trans starter and HW2 LLM results, HSE University course repository, documentation commit 86df0e8e84b1f37eb092a47295014d717fe41f50; frozen baseline code 799e54c0493cf7e2b014152548ae5c18ee24a8f5. https://github.com/dryjins/RecSys-LLMs/blob/main/project/far-trans/instructions/homework3.md. Reference metrics: project/far-trans-llm/HW2_RESULTS.md in the same repository.',
'[6] Qwen Team, official Qwen3-1.7B GGUF. https://huggingface.co/Qwen/Qwen3-1.7B-GGUF. Revision 90862c4b9d2787eaed51d12237eafdfe7c5f6077. Model SHA256: 061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a.',
'[7] G. Gerganov and contributors, llama.cpp, b12722. https://github.com/ggml-org/llama.cpp. Runtime commit e6443bd7eb970d940b0669cd9ea0d82d91d620a1.',
'[8] P. A. Vorozhtsov, Session 1 study plan and Session 2 risk-Encoder experiment; FAR-Trans Lab prior team milestone. Internal coursework, November 2026. Reused main experiment source commit '+I['experiment_commit']+'. Personal-check confirmation recorded in the prior Codex chat.'
]
refs.append('[9] V. Nosov, HW3_Nosov_Enhanced: Profile-Aware Zero-Shot LLM Re-Ranking for Financial Asset Recommendation on FAR-Trans, individual coursework, 2 December 2026. Supplied privately by the student; used for discussion methodology only. No raw execution audit of colleague results was performed.')
for ref in refs:p(html.escape(ref),'BodyCustom')
p('Primary paper abstracts and course documents were consulted on 2 December 2026. The related-work discussion is restricted to these sources; no claim of exhaustive novelty is made.','SmallCustom')
h('Reproducibility record')
p('Shared evaluation protocol SHA256:<br/>'+R['protocol_hash'],'SmallCustom')
p('Study artifacts: study_plan.json; hw3.py; test_hw3.py; frozen legacy source; outputs/main7 (reused original evidence); outputs/ablation2 (new requests and responses); outputs/hw3/results.json, predictions.jsonl, per_user.csv and verification.json. The submission archive includes user-level evidence locally. The public Git branch contains source, aggregate results and this PDF; raw data, model weights, user-level logs and session export are kept out of the public branch.','SmallCustom')

def frame(c,doc):
    w,hh=doc.pagesize;c.setStrokeColor(GOLD);c.setLineWidth(1);c.line(20*mm,hh-17*mm,w-20*mm,hh-17*mm)
    c.setFont('Helvetica',8);c.setFillColor(BLUE);c.drawString(20*mm,hh-14*mm,'HSE UNIVERSITY  |  LLM4REC  |  FAR-TRANS  |  SESSION 3')
    c.setFont('Helvetica',8);c.drawString(20*mm,13*mm,'Vorozhtsov  |  Development experiment, not official benchmark');c.drawRightString(w-20*mm,13*mm,str(doc.page))
out=ROOT/'submission/vorozhtsov_petr_session3_report.pdf';out.parent.mkdir(exist_ok=True)
doc=SimpleDocTemplate(str(out),pagesize=(210*mm,297*mm),rightMargin=18*mm,leftMargin=18*mm,topMargin=23*mm,bottomMargin=21*mm)
doc.build(story,onFirstPage=frame,onLaterPages=frame)
print(out)
