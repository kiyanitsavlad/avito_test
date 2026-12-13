"""Сравнение разных определений объединения первых кандидатов."""
import audit_g7 as m
import numpy as np
import pandas as pd
def compare():
    a=m.a
    df=m.cat[m.cat.fold>=0]
    base=set(df[df.hit].chat_id)
    gold=m.X[m.OO].target
    stacks=m.frames['FINAL'].loc[gold.index].top_raw
    f=set(gold.index[gold==stacks])
    hits={}; raw={}
    for n in m.QA+m.ENC:
        col='sp_'+n+'_exact' if n in m.QA else 's_'+n
        best=df.sort_values(col,ascending=False,kind='stable').drop_duplicates('chat_id')
        hits[n]=set(best[best.hit].chat_id)
    b=a.cam[(a.cam.fold>=0)&(a.cam.from_span==0)]
    best=b.sort_values('tfidf',ascending=False,kind='stable').drop_duplicates('chat_id')
    hits['TF-IDF G6']=set(best[best.hit].chat_id)
    a.z6=m.z;a.ids=m.keys
    for n in m.QA:
        h=a.span_top(n)
        h=h[(h['rank']==0)&h.chat_id.isin(gold.index)]
        raw[n]=set(h[h.top_raw==h.chat_id.map(gold)].chat_id)
    both=set.union(*hits.values())
    free=set.union(*raw.values())
    actual=set.union(*[hits[k] for k in m.ENC+['TF-IDF G6']])|free
    assert len(actual)==6688 and len(actual-base)==117 and len((actual&base)-f)==191
    lines=[]
    for n,ss in list(hits.items())+[(k+'_raw',kk) for k,kk in raw.items()]+[('V3',base),('Stack',f),('V3_winners',both),('QA_NER_raw',free),('all_winners',both|free),('archive_union',actual),('archive_with_stack',actual|f),('all_V3_and_raw',base|free)]:
        lines.append(dict(model=n,hit=len(ss),outside=len(ss-base),vs_stack=len(ss-f),correct_rank=len((ss&base)-f)))
    print(m.save(lines,'oracle_reconstruction').to_string(index=False))
if __name__=='__main__':
    from argparse import ArgumentParser
    parser=ArgumentParser()
    for k in ['data','g4','g6','g7','out']:parser.add_argument('--'+k,required=True)
    opts=parser.parse_args()
    m.start(opts.data,opts.g4,opts.g6,opts.g7,opts.out)
    compare()
