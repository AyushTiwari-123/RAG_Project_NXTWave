"""Evaluate the running API without loading a second copy of the embedding model."""
import json, os, re, sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

BASE=os.getenv('API_BASE_URL','http://127.0.0.1:8000').rstrip('/')
def request(path,payload=None):
    data=None if payload is None else json.dumps(payload).encode()
    req=Request(BASE+path,data=data,headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=120) as res:return json.loads(res.read())
def main():
    try:request('/api/health')
    except (URLError,HTTPError) as e:
        print(f'Cannot reach {BASE}. Start the FastAPI server first. ({e})',file=sys.stderr);return 2
    rows=json.loads((Path(__file__).parent/'questions.json').read_text())
    k=5; prec=[]; rec=[]; mrr=[]; facts=[]; sections=[]; abstain=[]; details=[]
    for item in rows:
        # Evaluation focuses on retrieval/grounding and avoids spending tokens on 25 LLM calls.
        result=request('/api/ask',{'question':item['question'],'history':[],'generate_answer':False})
        sources=result.get('sources',[]); expected=item['expected_source']
        ranks=[i+1 for i,s in enumerate(sources[:k]) if s['name']==expected] if expected else []
        passage=re.sub(r'\s+',' ',' '.join([result.get('answer','')]+[s.get('excerpt','') for s in sources]).lower())
        fact_score=None; section_hit=None
        if item['answerable']:
            prec.append(sum(s['name']==expected for s in sources[:k])/max(1,len(sources[:k])))
            rec.append(float(bool(ranks)));mrr.append(1/ranks[0] if ranks else 0)
            required=item.get('expected_answer_facts',[])
            if required:
                fact_score=sum(re.sub(r'\s+',' ',x.lower()) in passage for x in required)/len(required);facts.append(fact_score)
            section_hit=any(item.get('expected_section','').lower() in s.get('section','').lower() for s in sources)
            sections.append(float(section_hit))
            retrieval_pass=bool(ranks)
            evidence_complete=fact_score is None or fact_score>=1.0
            passed=retrieval_pass and evidence_complete
        else:
            passed=result.get('grounded') is False and not sources
            abstain.append(float(passed))
        details.append({'question':item['question'],'expected_source':expected,'expected_section':item.get('expected_section'),'retrieved_sources':[s['name'] for s in sources],'retrieved_sections':[s.get('section') for s in sources],'fact_recall':fact_score,'section_found':section_hit,'retrieval_pass':retrieval_pass if item['answerable'] else passed,'pass':passed,'answer':result.get('answer','')})
    report={'cases':len(rows),'answerable':sum(x['answerable'] for x in rows),'cases_passed':sum(d['pass'] for d in details),'precision_at_5':round(sum(prec)/len(prec),3),'document_recall_at_5':round(sum(rec)/len(rec),3),'mrr':round(sum(mrr)/len(mrr),3),'fact_evidence_recall_at_5':round(sum(facts)/len(facts),3) if facts else None,'section_recall_at_5':round(sum(sections)/len(sections),3) if sections else None,'unsupported_abstention_accuracy':round(sum(abstain)/len(abstain),3) if abstain else None,'details':details}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0
if __name__=='__main__':raise SystemExit(main())
