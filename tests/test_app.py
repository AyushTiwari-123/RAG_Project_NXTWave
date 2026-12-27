from fastapi.testclient import TestClient
import main

def test_pdf_chunk_keeps_currency_and_section():
    chunks=main.split_text('Section 4: Loan Terms\nMinimum deposit is ■1,000.','sample_1.pdf',2)
    assert chunks
    assert '₹1,000' in chunks[0]['text']
    assert chunks[0]['page']==2
    assert chunks[0]['source']=='sample_1.pdf'

def test_table_of_contents_is_removed_and_faq_section_is_resolved():
    pages=[main.clean_pdf_text('Table of Contents\nSection 1: Fake Clause 1\nSection 2: Fake Clause 2\nSection 1: FD Rates\nMinimum deposit is ₹1,000.')]
    section_map=main.make_section_map(pages)
    chunk=main.split_text('Q001: Under Section 1, senior rate is 8%.', 'sample_1.pdf', 8, section_map=section_map)[0]
    assert 'Fake Clause' not in pages[0]
    assert chunk['section'].startswith('FD Rates')

def test_product_subsection_labels_are_resolved_for_faqs():
    text='Section 1: Card Tiers\n1.2 FinBase Luxe Credit Card (Lifestyle & Travel)\nJoining fee is ₹999.'
    section_map=main.make_section_map([text])
    faq=main.split_text('Q042: Under Section 1.2, annual spend waiver applies.', 'sample_3.pdf', 20, section_map=section_map)[0]
    assert faq['section']=='FinBase Luxe Credit Card (Lifestyle & Travel)'

def test_faq_nested_section_reference_falls_back_to_parent_heading():
    section_map=main.make_section_map(['Section 2: Borrower Eligibility Criteria\n2.3 Minimum Credit Score Requirements'])
    faq=main.split_text('Q007: A minimum bureau credit score of 720 is required under Section 2.3.', 'sample_5.pdf', 10, section_map=section_map)[0]
    assert faq['section']=='Borrower Eligibility Criteria'

def test_section_transition_and_continued_page_keep_correct_metadata():
    text=('Daily Balance Slab: 3.50% p.a., 6.00% p.a., and 7.00% p.a. '
          'Interest is compounded and credited quarterly. Section 3: Electronic Fund Transfer Limits & Charges')
    chunks=main.split_text(text,'sample_4.pdf',2,default_section='Tiered Savings Account Interest Rate Slabs')
    assert chunks[0]['section']=='Tiered Savings Account Interest Rate Slabs'
    assert chunks[1]['section']=='Electronic Fund Transfer Limits & Charges'

def test_unsupported_question_abstains(monkeypatch):
    monkeypatch.setattr(main,'retrieve',lambda query:[({'id':'x','text':'Personal loans have tenures up to sixty months.','source':'sample_5.pdf','page':3,'section':'Loan terms'},.35)])
    result=main.ask(main.Ask(question='Does FinBase provide a 30-year home loan?'))
    assert result['grounded'] is False
    assert result['sources']==[]
    assert 'couldn’t' in result['answer'] or "couldn't" in result['answer']

def test_general_knowledge_question_abstains_without_exposing_irrelevant_sources(monkeypatch):
    hit=({'id':'india','text':'Video KYC customers must be physically present in India.','source':'sample_6.pdf','page':2,'section':'Video KYC'},.236)
    monkeypatch.setattr(main,'retrieve',lambda query:[hit])
    result=main.ask(main.Ask(question='Who is the Prime Minister of India?'))
    assert result['grounded'] is False
    assert result['sources']==[]
    assert result['generation_used'] is False
    assert result['generation_status']=='out_of_scope'

def test_short_finbase_followup_uses_prior_question_scope(monkeypatch):
    hit=({'id':'fd','text':'Senior citizens aged 60 and above receive an additional 0.50% p.a. on fixed deposits.','source':'sample_1.pdf','page':1,'section':'Fixed Deposit Rates'},.8)
    monkeypatch.setattr(main,'retrieve',lambda query:[hit])
    result=main.ask(main.Ask(question='What about senior citizens?',history=[main.ChatTurn(role='user',content='What is the fixed deposit rate?')],generate_answer=False))
    assert result['grounded'] is True
    assert result['sources'][0]['name']=='sample_1.pdf'

def test_direct_minimum_amount_cites_supporting_chunk(monkeypatch):
    hit=({'id':'sample_1.pdf:1:0','text':'Fixed Deposits starting with a minimum deposit of ₹1,000 up to ₹50,00,000 per booking.','source':'sample_1.pdf','page':1,'section':'Fixed Deposit Tenures'},.82)
    monkeypatch.setattr(main,'retrieve',lambda query:[hit])
    result=main.ask(main.Ask(question='What is the minimum fixed deposit amount?',generate_answer=False))
    assert '₹1,000' in result['answer']
    assert result['sources'][0]['name']=='sample_1.pdf'
    assert result['sources'][0]['page']==1
    assert '[Source 1]' in result['answer']

def test_health_has_readiness_fields():
    from fastapi import Response
    http=Response(); result=main.health(http)
    assert {'status','documents','chunks','semantic','generation','generation_configured'} <= set(result)
    assert http.status_code in (200,503)

def test_model_citations_are_limited_to_retrieved_sources():
    assert main.validate_citations('Fees are 1%. [1] [7]',1)=='Fees are 1%. [1]'

def test_evaluation_mode_skips_gemini(monkeypatch):
    hit=({'id':'x','text':'FinBase repayments use NACH, e-NACH, or UPI AutoPay.','source':'sample_5.pdf','page':3,'section':'Repayment'},.81)
    monkeypatch.setattr(main,'retrieve',lambda query:[hit])
    monkeypatch.setattr(main,'answer_with_gemini',lambda *args: (_ for _ in ()).throw(AssertionError('should not call Gemini')))
    result=main.ask(main.Ask(question='How do repayments work?',generate_answer=False))
    assert result['generation_used'] is False
    assert result['generation_status']=='not_requested'

def test_extract_fallback_does_not_claim_generation_is_disabled():
    hit=({'id':'x','text':'All repayments must be executed via NACH, e-NACH, or UPI AutoPay. EMIs are debited on the 5th calendar day of each month.','source':'sample_5.pdf','page':3,'section':'Repayment'},.81)
    answer=main.lexical_answer('How do repayments work?', [hit])
    assert 'closest supporting passages' in answer
    assert 'generation enabled' not in answer
    assert '[1]' in answer

def test_duplicate_generated_faqs_share_a_signature():
    first='Q069: What is the maximum FD deposit? (Wealth product query 69) The maximum amount is ₹50,00,000. [Reference Wealth Guidelines: Clause WLTH-POL-069].'
    second='Q099: What is the maximum FD deposit? (Wealth product query 99) The maximum amount is ₹50,00,000. [Reference Wealth Guidelines: Clause WLTH-POL-099].'
    assert main.passage_signature(first)==main.passage_signature(second)

def test_exact_minimum_deposit_evidence_is_promoted_over_semantic_matches(monkeypatch):
    passages=[
        {'id':'tds','text':'Q013: How can I avoid TDS deduction on my fixed deposit interest earnings? Submit Form 15G or 15H.','source':'sample_1.pdf','page':10,'section':'Tax Deducted at Source'},
        {'id':'minimum','text':'Fixed Deposits starting with a minimum deposit of ₹1,000 up to ₹50,00,000 per booking.','source':'sample_1.pdf','page':1,'section':'Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage'},
        {'id':'early','text':'Premature withdrawal incurs a penalty of 1.00% and zero interest under seven days.','source':'sample_1.pdf','page':2,'section':'Premature Liquidation and Penalties'},
        {'id':'maximum','text':'The maximum amount per single FD booking is ₹50,00,000.','source':'sample_1.pdf','page':19,'section':'Fixed Deposit Tenures, Interest Rates, and Senior Citizen Advantage'},
    ]
    class Collection:
        def count(self): return len(passages)
        def query(self,**kwargs):
            return {'ids':[[p['id'] for p in passages]],'documents':[[p['text'] for p in passages]],'metadatas':[[{k:p[k] for k in ('source','page','section')} for p in passages]],'distances':[[.05,.4,.4,.4]]}
    class Embedder:
        def encode(self,*args,**kwargs):
            class Encoded:
                def tolist(self): return [[0.1,0.2]]
            return Encoded()
    monkeypatch.setattr(main,'get_collection',lambda:Collection())
    monkeypatch.setattr(main,'embedder',Embedder())
    monkeypatch.setattr(main,'chunks',passages)
    hits=main.retrieve('What is the minimum fixed deposit amount?')
    assert hits[0][0]['id']=='minimum'
    assert hits[0][1]==1.0

def test_policy_specific_retrieval_promotes_complete_evidence(monkeypatch):
    passages=[
        {'id':'decoy-upi','text':'UPI payment support and account transaction details.','source':'sample_2.pdf','page':20,'section':'Other UPI policy'},
        {'id':'upi-debit','text':'When money is debited and the beneficiary does not receive the credit, failed transactions are automatically reversed and credited within T+2 business days.','source':'sample_2.pdf','page':2,'section':'Merchant Disputes, Chargebacks, and Provisional Credit'},
        {'id':'upi-compensation','text':'Delayed Reversal Compensation: If auto-reversal exceeds T+2 business days, FinBase compensates ₹100 per calendar day.','source':'sample_2.pdf','page':2,'section':'Merchant Disputes, Chargebacks, and Provisional Credit'},
        {'id':'upi-pin','text':'Following a PIN reset, outward UPI payments are limited to ₹5,000 during the initial 24 hours.','source':'sample_2.pdf','page':1,'section':'UPI Limits and 24-Hour Security Cooling Period'},
        {'id':'decoy-card','text':'FinBase card fees and rewards information.','source':'sample_3.pdf','page':20,'section':'Cardholder FAQ Directory'},
        {'id':'neo-fee','text':'Section 21: Master Schedule of Credit Card Fees. Annual Membership Fee: FinBase Neo ₹0 (Lifetime Free).','source':'sample_3.pdf','page':9,'section':'Master Schedule of Credit Card Fees and Penalties'},
        {'id':'luxe-waiver','text':'1.2 FinBase Luxe Credit Card (Lifestyle & Travel). The ₹999 annual fee is waived when annual spends exceed ₹1,20,000 during the preceding membership year.','source':'sample_3.pdf','page':2,'section':'FinBase Luxe Credit Card (Lifestyle & Travel)'},
        {'id':'decoy-savings','text':'Savings account transfer and balance information.','source':'sample_4.pdf','page':20,'section':'Other savings terms'},
        {'id':'savings-rates','text':'Daily Balance Slab: 3.50% p.a. up to ₹1,00,000; 6.00% p.a. up to ₹10,00,000; 7.00% p.a. above ₹10,00,000.','source':'sample_4.pdf','page':2,'section':'Tiered Savings Account Interest Rate Slabs'},
        {'id':'savings-credit','text':'Tiered Savings Account Interest Rate Slabs: Interest is compounded and credited quarterly to the savings account.','source':'sample_4.pdf','page':1,'section':'Tiered Savings Account Interest Rate Slabs'},
        {'id':'atm-policy','text':'FinBase Partner ATMs: 5 free cash withdrawals per calendar month. Non-Partner ATMs: 3 free withdrawals per month in metro cities. Subsequent withdrawals incur ₹21 + 18% GST.','source':'sample_4.pdf','page':2,'section':'Electronic Fund Transfer Limits & Charges'},
    ]
    class Collection:
        def count(self): return len(passages)
        def query(self,**kwargs):
            source=kwargs.get('where',{}).get('source')
            decoy=next(p for p in passages if p['source']==source and p['id'].startswith('decoy'))
            return {'ids':[[decoy['id']]],'documents':[[decoy['text']]],'metadatas':[[{k:decoy[k] for k in ('source','page','section')}]],'distances':[[.1]]}
    class Embedder:
        def encode(self,*args,**kwargs):
            class Encoded:
                def tolist(self): return [[.1,.2]]
            return Encoded()
    monkeypatch.setattr(main,'get_collection',lambda:Collection())
    monkeypatch.setattr(main,'embedder',Embedder())
    monkeypatch.setattr(main,'chunks',passages)

    cases=[
        ('What should I do if a UPI transaction is debited but the receiver did not get it?','upi-debit'),
        ('How are UPI complaints and compensation handled?','upi-compensation'),
        ('What is the UPI limit during the first day after resetting my PIN?','upi-pin'),
        ('Does the FinBase Neo credit card have an annual fee?','neo-fee'),
        ('What annual spend waives the Luxe card annual fee?','luxe-waiver'),
    ]
    for question,expected_id in cases:
        hits=main.retrieve(question)
        assert hits[0][0]['id']==expected_id, question

    savings=main.retrieve('What interest rate does the savings account pay?')
    selected={chunk['id'] for chunk,_ in savings}
    assert {'savings-rates','savings-credit'} <= selected

    atm=main.retrieve('What are the ATM withdrawal charges for a savings account?')
    assert atm[0][0]['id']=='atm-policy'

def test_generation_provider_failure_is_reported_without_error_details(monkeypatch):
    hit=({'id':'x','text':'Minimum deposit is ₹1,000.','source':'sample_1.pdf','page':1,'section':'Fixed deposits'},.8)
    class ProviderError(Exception):
        code=403
    monkeypatch.setattr(main,'retrieve',lambda query:[hit])
    monkeypatch.setenv('GEMINI_API_KEY','test-key')
    monkeypatch.setattr(main,'answer_with_gemini',lambda *args: (_ for _ in ()).throw(ProviderError('private details')))
    result=main.ask(main.Ask(question='What is the minimum fixed deposit amount?'))
    assert result['generation_status']=='provider_error'
    assert result['generation_error']=='ProviderError'
    assert result['generation_error_code']==403
    assert 'private details' not in str(result)
