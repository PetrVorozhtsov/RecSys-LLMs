"""Build the final Session 3 report with personal verification and source roles."""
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
S.add(ParagraphStyle(name='BodyCustom',fontName='Helvetica',fontSize=9.25,leading=12,spaceAfter=5))
S.add(ParagraphStyle(name='SmallCustom',fontName='Helvetica',fontSize=8,leading=10,spaceAfter=4))
S.add(ParagraphStyle(name='ReferenceCustom',fontName='Helvetica',fontSize=8.5,leading=10.6,spaceAfter=3))
S.add(ParagraphStyle(name='ReferenceNote',fontName='Helvetica-Oblique',fontSize=8,leading=10,spaceAfter=7))
S.add(ParagraphStyle(name='TitleCustom',fontName='Helvetica-Bold',fontSize=20,leading=23,textColor=BLUE,spaceAfter=12))
S.add(ParagraphStyle(name='HeadingCustom',fontName='Helvetica-Bold',fontSize=12,leading=15,textColor=BLUE,spaceBefore=9,spaceAfter=6))
story=[]
def p(t,style='BodyCustom'):story.append(Paragraph(t,S[style]))
def h(t):p(t,'HeadingCustom')
def table(rows,widths=None):
    header=ParagraphStyle('th',parent=S['SmallCustom'],textColor=colors.white,fontName='Helvetica-Bold')
    values=[[Paragraph(str(v),header if i==0 else S['SmallCustom']) for v in row] for i,row in enumerate(rows)]
    t=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),BLUE),('TEXTCOLOR',(0,0),(-1,0),colors.white),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F0F4F7'),colors.white]),('LINEBELOW',(0,0),(-1,0),1,GOLD)]))
    story.append(t);story.append(Spacer(1,7))
def page():story.append(PageBreak())
def f(v):return f'{v:.4f}'
M=R['methods'];D=R['profile_diagnostics'];P=R['paired']

p('When More Risk Features Do Not Help:<br/>A Controlled LLM-Encoder Ablation','TitleCustom')
p('FAR-Trans | Session 3 / Homework 3 | Development study | 2 December 2026','SmallCustom')
p(html.escape(I['name'])+' | '+html.escape(I['team'])+' | '+html.escape(I['email']),'SmallCustom')
p('Repository: github.com/PetrVorozhtsov/RecSys-LLMs<br/>Branch: hw9-risk-ablation<br/>Experiment source commit: '+I.get('hw3_experiment_commit','pending source commit'),'SmallCustom')
h('Abstract')
p('We test whether a small open-weight LLM encoding seven historical price-risk bands improves Top-10 purchase prediction over a recency-frequency profile built from the same input. We retain the frozen 100-user development cohort and four course baselines. The primary seven-feature comparison reuses 100 genuine HW2 model calls; a new ablation makes 100 calls after removing five risk dimensions from both history and scoring. Seven-feature LLM nDCG@10 is '+f(M['llm_risk']['ndcg_at_10'])+' versus '+f(M['statistical_risk']['ndcg_at_10'])+' for its statistical control. The two-feature LLM obtains '+f(M['llm_risk_2']['ndcg_at_10'])+'. The two-feature statistical control reaches '+f(M['statistical_risk_2']['ndcg_at_10'])+', exceeding the seven-feature control on this cohort. Both LLM variants reproduce the user-kNN Top-10 for all 100 users. Format validity therefore does not establish useful risk encoding. The result is a reproducible negative finding for this model, prompt, schema, scorer and cohort; it is not an official benchmark or a general claim about LLMs.')
h('1. Introduction')
p('Our existing question is whether an LLM-derived investor profile improves ranking when the intervention is restricted to how the same purchase history is summarized. We continue the seven-feature Encoder design from Session 1 rather than switching to news RAG. The population is the deterministic warm-user FAR-Trans sample; the outcome is purchase-ranking nDCG@10; the matched comparator is an exponentially weighted statistical profile.')
p('The research contribution is a controlled comparison plus a feature-family ablation and a mechanistic failure analysis. For a recommendation-system developer, an unsupported complex component adds inference cost without demonstrated ranking value. The experiment informs that component choice. It does not measure investment suitability, returns or user acceptance.')
h('2. Related Work')
table([['Study','Connection and boundary'],['Sanz-Cruzado et al., FAR-Trans [1]','Public transactions and prices support reproducible financial recommendation; this teaching split is separate from the paper benchmark.'],['Zhou et al., language profiles [2]','An LLM can encode history into a profile. Their MovieLens natural-language encoder/decoder differs from our numeric risk distributions and fixed scorer.'],['Spadea & Seneviratne, FLARKO [3]','Structured financial histories motivate context control. Their knowledge-graph and alignment training are outside this small inference-only study.'],['Lyu et al., LLM-Rec [4]','Item-text enrichment motivates the supplied course Encoder comparator. It differs from our user-risk representation.']], [150,340])
p('The student personally studied the scientific sources [1-4] in full; source-specific contributions are annotated in References.','SmallCustom')
p('Nearest conceptual prior work: history-to-profile encoding [2]. The narrow question here is whether seven measured risk-band dimensions add value relative to two under an identical retrieval/scoring pipeline, not whether language profiles universally work.','SmallCustom')
page()
h('3. Method')
p('<b>Data and time boundary.</b> Use the four public FAR-Trans CSVs [1]. Cutoff is 1 June 2021 exclusive for inputs; future Buy labels lie in [1 June, 1 July 2021). The cohort is fixed by the starter SHA256 seed-42 order among users with past purchases. All methods retain 100 users, including 89 with no future purchase; repeats are allowed. There are 767 eligible assets. Eligibility requires pre-cutoff metadata and a positive historical close. Exact duplicate rows and reconstructed initial positions are excluded. Metadata are taken strictly before the relevant date.')
p('<b>Seven risk measures.</b> From each [as-of minus 90 days, as-of) price window compute log-return volatility, maximum drawdown, downside RMS, worst five-interval return, current drawdown, fraction of prices in drawdown above 5%, and recent-minus-window volatility. Require 40 valid changes, no return crossing a gap above seven days, and a close at most seven days old. Missing/flat windows are unknown. Bands use same-category historical 33rd/67th percentiles; worst return is direction-reversed. Historical purchase bands use that purchase date, never the prediction-date price history.')
p('<b>Representation and matched control.</b> At most 40 chronological purchases are encoded as ages and seven band values (low/mid/high or unknown). The LLM sees no IDs, names, questionnaires or future labels. Each profile is seven probability triples. The statistical control sums weights 2<super>-age/90</super> within each band. Unknown dimensions are uniform for both methods. No model is trained.')
p('<b>Retrieval and scoring.</b> Binary purchase-cosine user-kNN excludes the target user and uses 50 neighbors. It yields at most 50 candidates; popularity fills only pools shorter than ten. All custom comparisons use the same frozen candidate IDs and order. The shared score is 0.75 times normalized kNN rank prior plus 0.25 times average profile probability of the candidate bands. Unknown candidate bands contribute 1/3; ties preserve prior order. Output is ten unique eligible candidate IDs.')
h('3.1 Focused ablation: seven features versus two')
p('Retain only volatility and maximum drawdown. Mask the other five historical band values to null before new inference; retain the identical prompt template, seven-triple JSON schema and decoding settings. Ignore the five inactive candidate dimensions during scoring. Average over two active dimensions, preserving total risk-block weight 0.25. Compute a separately matched two-feature statistical control. This intervention tests the extra feature family end-to-end. Each active dimension receives more weight (0.25/2 instead of 0.25/7), so it does not separately isolate information removal, normalization, or individual risk measures. A no-risk user-kNN row is an additional removal control.')
p('The intervention was specified in the earlier study and frozen in study_plan.json before the new calls. No cohort, prompt or hyperparameter was selected using ablation labels or scores. Existing HW2 outcomes were already known, so all reported results are explicitly development results.')
h('3.2 Execution and reproducibility')
p('Qwen3-1.7B official GGUF Q8_0 [6], model revision 90862c4b9d2787eaed51d12237eafdfe7c5f6077; llama.cpp b12722, commit e6443bd7eb970d940b0669cd9ea0d82d91d620a1. Hardware: NVIDIA GTX 1650 4 GiB, Vulkan; context 4096, one slot, eight CPU threads. Greedy generation: temperature 0, top-k 1, top-p 1, seed 42, thinking off, 256 output tokens, shape/range JSON schema. The schema does not enforce semantic correctness. Invalid output falls back to the corresponding statistical profile and remains in evaluation; there is no semantic repair or quality-based retry.')
p('Full data hashes and protocol hash are saved, together with prompt/model hashes, raw outputs, tokens and timings. Main7 reuses HW2 calls; ablation2 is new local inference. No training was performed. Original main-run risk-feature preparation took 73.1489 s, separately from its 11.4723 s four-baseline loading/evaluation run. HW3 reuses those as-of features; new masking/serialization time and model-load time were not instrumented and are not represented as zero. The four classical baselines are rerun from raw CSVs and checked against the preserved predictions. Automated verification independently recomputes 900 user-method scores and validates 9000 recommendation IDs.','SmallCustom')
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
p('Both LLM variants yield '+str(D['main7']['effective_nonuniform_profiles'])+' and '+str(D['ablation2']['effective_nonuniform_profiles'])+' nonuniform effective profiles respectively (threshold: maximum distance from 1/3 at least 0.001). Their Top-10 matches user-kNN for '+str(D['llm_risk']['same_top10_as_knn'])+'/100 and '+str(D['llm_risk_2']['same_top10_as_knn'])+'/100 users. Thus the measured LLM advantage over the statistical control is not evidence that the Encoder learned useful risk structure. Removing five features does not restore useful encoding in this tested configuration. In contrast, the two-feature statistical profile improves all-user nDCG from '+f(M['statistical_risk']['ndcg_at_10'])+' to '+f(M['statistical_risk_2']['ndcg_at_10'])+' (four users improve, 96 tie, none worsen). It is numerically the strongest locally evaluated method here. The result supports testing simpler measurable profiles before more complex encoders; generalization remains untested.')
p('<b>Mechanism.</b> A perfectly uniform profile contributes the same constant 0.25/3 to every candidate and cancels from ranking. If every effective probability is within epsilon of 1/3, the maximum pairwise risk-score perturbation is 0.5 epsilon. At epsilon=0.001 this is 0.0005, below the smallest adjacent rank-prior gap 0.75/49 = 0.015306 for pools of at most 50. Near-uniform outputs therefore cannot reorder candidates under this scorer. This is a mathematical consequence of the saved profiles; it does not identify why the model emitted them.')
selected=sorted(R['failure_cases'],key=lambda x:x['scores']['llm_risk']-x['scores']['statistical_risk'],reverse=True)[:3]
table([['Anonymous cohort case','Truth / in candidates','kNN = LLM7','Stat7','Stat2']]+[[str(c['cohort_index']),str(c['future_assets'])+' / '+str(c['candidate_hits']),f(c['scores']['llm_risk']),f(c['scores']['statistical_risk']),f(c['scores']['statistical_risk_2'])] for c in selected],[140,110,80,80,80])
p('Cases are identified by frozen cohort position rather than customer ID; all 11 labelled cases are in results.json. Missing risk bands reduce available information, and retrieval misses two of 18 user-asset labels. Eighty-nine empty-truth users dilute every all-user mean under the required zero convention; they are retained. The earlier unconstrained three-user format pilot had two invalid outputs, whereas the fixed schema solved structural validity without solving semantic collapse.')
h('5.2 Different approaches and team discussion')
p('Vladimir Nosov [9] tests an LLM as a Ranker: it directly reorders fixed candidates, with or without a supplied customer profile (customer type, risk level and investment capacity). This study uses the LLM as an Encoder: purchase ages and measured price-risk bands produce probability profiles consumed by a fixed scorer. Our profile describes observed purchase-risk patterns, rather than supplied questionnaire fields.')
p('Nosov reports nDCG@10 of 0.0381 without the customer profile and 0.0368 with it; adding the profile improves no user and worsens two. The numerical LLM gain over his recency-frequency control does not pass his declared joint significance criterion. Here, both LLM profiles equal kNN at 0.0285; the two-feature statistical profile reaches 0.0334 versus 0.0267 for seven features. Thus his tested metadata block adds no demonstrated ranking benefit, whereas our tested Encoder produces near-uniform profiles with no incremental ranking effect.')
p('These are complementary component studies, not a head-to-head comparison of Ranker and Encoder. Nosov uses 20 kNN neighbors and a bfloat16 backend; this study uses 50 neighbors and Q8_0. Initial kNN scores already differ (0.0346 versus 0.0285). Shared discussion supports matched inputs, separate retrieval/ranking diagnostics and explicit uncertainty. The student retains the original risk-Encoder question; a combined Encoder/Ranker or selective-routing design remains a future study.','SmallCustom')
h('5.3 Limitations')
p('Only 11 users have future purchases. The single development cohort, quantized model, greedy prompt with an explicit uniform-output example, missing risk bands and strong kNN prior limit generalization. Prompt anchoring and model capacity are hypotheses, not isolated causes. The feature-family ablation also changes per-dimension weights. No official final set was used. Next, diagnose contrasting earlier histories and a prompt without the literal uniform example before evaluating a frozen change on separate development data.')
page()
h('5.4 Personal verification and dataset checks')
p('<b>Personal verification (2 December 2026).</b> I manually validated the verification results and checked the selected dataset examples documented in the journal. For cohort user 39, the sole relevant asset GRS393503008 appears at ranks 3, 4 and 1 for LLM/kNN, Stat7 and Stat2, giving nDCG@10 of 0.5000, 0.4307 and 1.0000 respectively (IDCG = 1). The price example gives (1 - 8.72/9.80) x 100 = 11.0204% drawdown. The automated audit matched all 900 scores and 9000 recommendation positions, checked 100 ablation pairs and passed 79 tests. I verified the selected calculations and reviewed the evidence; exhaustive temporal, membership and cohort-wide checks were automated.')
p('The nDCG example is tied to saved predictions and raw future Buy labels. The drawdown example uses GRS434003000: a 9.80 EUR peak on 9 April 2021 followed by an 8.72 EUR trough on 11 May, in the pre-28-May purchase window. These are selected numerical checks; they do not imply manual inspection of every original transaction. The detailed validation journal and worksheet are included in the submission archive.')
h('Reproducible verification script')
script_url='https://github.com/PetrVorozhtsov/RecSys-LLMs/blob/35146c488a08beaea56d8db79017ab1c56c178cd/project/far-trans/student_work/vorozhtsov-hw3/student_verify.py'
p('Runnable code: <link href="'+script_url+'" color="#163A56"><u>student_verify.py on GitHub (commit 35146c4)</u></link>. The companion STUDENT_VERIFY.md gives commands and artifact requirements.')
p('The script deterministically selects 20 raw transaction rows from all 388,048 rows with seed 42, without filtering by the experiment cohort, dates or outcomes. It checks row policy, as-of metadata and pre-as-of prices, and separately recomputes drawdown and volatility. Insufficient windows remain unknown. The recorded spot check passed 20/20; 14 windows had sufficient coverage. The full-audit mode additionally checks all 15 stages of the journal using saved experiment artifacts. Sampling alone is explicitly marked as a partial check. No new model calls are needed.')
h('Personal source review and contribution')
p('I personally read [1-5], [8] and [9] in full. They informed the development and refinement of my idea, research question, experimental design and interpretation. My earlier work [8] established the seven-feature question; Nosov\'s later report [9] informed discussion and further design. The bibliography identifies each source\'s role. My confirmations of independent numerical verification and source reading are preserved in the updated session export.')
h('6. AI Usage Disclosure')
p('The student defined and retained the research question, personally studied the listed sources and independently repeated the numerical and dataset checks. Codex assisted with implementation, local model execution, automated audits and manuscript preparation. Technical sources [6] and [7] were consulted by Codex to pin the model and inference runtime. Qwen is the experimental model. Automatic bulk checks and the student\'s selected manual validation are distinguished above. The session export preserves visible messages, generated code, tool calls, results and the student\'s confirmations; original bank data and pretrained weights were accepted from public releases.','SmallCustom')
h('Reproducibility record')
p('Experiment source: '+I['hw3_experiment_commit']+'; original main-run source: '+I['experiment_commit']+'. Verification code: 35146c488a08beaea56d8db79017ab1c56c178cd.','SmallCustom')
p('Shared evaluation protocol SHA256:<br/>'+R['protocol_hash'],'SmallCustom')
p('The archive contains the frozen plan, source and hashes, genuine main7 and ablation2 model outputs, per-user predictions/metrics, the detailed verification journal, spot-check worksheets and the updated AI-session export. Public Git contains source, aggregate results and this PDF; raw data, model weights and user-level logs are kept in the local submission package.','SmallCustom')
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
'[8] P. A. Vorozhtsov, Session 1 study plan and Session 2 risk-Encoder experiment; FAR-Trans Lab prior team milestone. Internal coursework, November 2026. Reused main experiment source commit '+I['experiment_commit']+'. Personal verification and source-reading confirmations are preserved in the working-session export.'
]
refs.append('[9] V. Nosov, HW3_Nosov_Enhanced: Profile-Aware Zero-Shot LLM Re-Ranking for Financial Asset Recommendation on FAR-Trans, individual coursework, 2 December 2026. Supplied privately by the student; used for team discussion and comparison of approaches and conclusions. Colleague figures are attributed reported results, not independently rerun here.')
roles=[
 'Student: read in full. Basis for data provenance, financial recommendation context and the temporal evaluation design.',
 'Student: read in full. Basis for the history-to-profile Encoder idea; its natural-language MovieLens profiles are distinguished from our measured risk distributions.',
 'Student: read in full. Financial history and market-context motivation; the knowledge-graph and alignment-training method is related work, not implemented here.',
 'Student: read in full. Literature basis for LLM text enrichment and the supplied asset-Encoder reference comparison.',
 'Student: read in full. Basis for HW3 requirements, baseline selection, development evaluation and reporting rules.',
 'Codex technical source. Exact experimental model, Q8_0 file, revision and SHA256 for reproducibility.',
 'Codex technical source. Local GGUF/Vulkan inference engine and its pinned implementation version.',
 'Student: own prior study and team materials, reviewed in full. Origin of the continuing research question and provenance of reused main-run evidence.',
 'Student: read in full. Post-HW2 team discussion, matched-control design and interpretation of profile interventions; contribution to refinement of the study.'
]
for ref,role in zip(refs,roles):
 p(html.escape(ref),'ReferenceCustom')
 p(html.escape(role),'ReferenceNote')
p('The student confirmed full personal study of [1-5], [8] and [9] and independent repetition of the numerical checks in the working session. Source annotations describe their role in this study; no exhaustive novelty claim is made.','SmallCustom')

def frame(c,doc):
    w,hh=doc.pagesize;c.setStrokeColor(GOLD);c.setLineWidth(1);c.line(20*mm,hh-17*mm,w-20*mm,hh-17*mm)
    c.setFont('Helvetica',8);c.setFillColor(BLUE);c.drawString(20*mm,hh-14*mm,'HSE UNIVERSITY  |  LLM4REC  |  FAR-TRANS  |  SESSION 3')
    c.setFont('Helvetica',8);c.drawString(20*mm,13*mm,'Vorozhtsov  |  Development experiment, not official benchmark');c.drawRightString(w-20*mm,13*mm,str(doc.page))
out=ROOT/'submission/vorozhtsov_petr_session3_report.pdf';out.parent.mkdir(exist_ok=True)
doc=SimpleDocTemplate(str(out),pagesize=(210*mm,297*mm),rightMargin=18*mm,leftMargin=18*mm,topMargin=23*mm,bottomMargin=21*mm)
doc.build(story,onFirstPage=frame,onLaterPages=frame)
print(out)
