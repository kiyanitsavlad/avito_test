"""Проверка фактического запуска G6 и сравнение с G4. Файлы читаются напрямую из ZIP."""
import argparse, csv, gzip, hashlib, io, json, zipfile, re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

V=['Goods','Transport','Realty','Services']
N='NONE'
def sha(x):
    return hashlib.sha256(x).hexdigest()

def read(archive, name, **kw):
    return pd.read_csv(io.BytesIO(archive.read(name)),**kw)

def state(y,p):
    y,p=np.asarray(y),np.asarray(p)
    return np.select([(p==N)&(y==N),y==N,p==N,p!=y],[0,1,2,3],4).astype(int)

def f1_count(a):
    return 2*a[...,4]/np.maximum(1,a[...,1]+a[...,2]+2*(a[...,3]+a[...,4]))

def metric(s,v):
    return np.array([f1_count(np.bincount(s[v==z],minlength=5)) for z in V])

def detail(s):
    tn,fp,miss,wrong,c=map(int,np.bincount(s,minlength=5))
    p,t=fp+wrong+c,miss+wrong+c
    return dict(n=len(s),P=p,T=t,C=c,precision=c/max(p,1),recall=c/max(t,1),f1=2*c/max(p+t,1),
                correct_none=tn,extra=fp,miss=miss,wrong=wrong,errors=fp+miss+wrong)

def paired(a,b,v,n=50000):
    # Внутри каждой вертикали выбираем пары состояний с возвращением.
    rng=np.random.default_rng(42)
    boot=[]
    for z in V:
        m=v==z
        f=np.bincount(5*a[m]+b[m],minlength=25)
        bts=rng.multinomial(int(m.sum()),f/m.sum(),size=n).reshape(-1,5,5)
        boot.append(f1_count(bts.sum(1))-f1_count(bts.sum(2)))
    delta=metric(b,v)-metric(a,v)
    rows=[]
    for k,z in enumerate(V+['macro']):
        m=v==z if k<4 else np.ones(len(v),bool)
        x=boot[k] if k<4 else np.mean(boot,axis=0)
        lo,hi=np.quantile(x,[.025,.975])
        ca=np.isin(a,[0,4])
        cb=np.isin(b,[0,4])
        rows.append(dict(vertical=z,delta=delta[k] if k<4 else delta.mean(),lo=lo,hi=hi,
                         fixed=int((m&~ca&cb).sum()),broken=int((m&ca&~cb).sum()),
                         both_bad=int((m&~ca&~cb).sum()),both_right=int((m&ca&cb).sum())))
    return rows

def save(rows,name):
    f=pd.DataFrame(rows)
    f.to_csv(dest/(name+'.csv'),index=False,float_format='%.9f')
    return f

def prepare(data,g4,g6,output):
    global dest,z6,ids,parts,choice,names,winner,preds,states,run,short,cam,rawtables,rawindex
    dest=Path(output)
    dest.mkdir(parents=True,exist_ok=True)
    z6=zipfile.ZipFile(g6)
    z4=zipfile.ZipFile(g4)
    d=zipfile.ZipFile(data)
    for z in (z4,z6,d):
        assert z.testzip() is None
    ids={Path(n).name:n for n in z6.namelist()}
    assert len([n for n in z6.namelist() if n.endswith('/reports/run.json')])==1
    run=json.loads(z6.read(ids['run.json']))
    choice=json.loads(z6.read(ids['choice.json']))
    winner=choice['choice']
    assert winner==run['choice']
    assert run['scheme']=='5fold' and run['sample'] is None and not run['failed']
    for n,h in run['workers'].items():
        assert sha(z6.read(ids[n]))==h
    assert {i['name'] for i in run['models'].values()}==set(run['active'])
    for n in run['active']:
        for k in range(5):
            assert sum(p.startswith(f'{n}_f{k}_') for p in ids)==1
    g4_info=json.loads(z4.read('run.json'))
    g4_choice=json.loads(z4.read('choice.json'))
    assert run['raw_sha']==g4_info['sha256']
    parts={}
    for s in ['train','val','test']:
        f=next(n for n in d.namelist() if Path(n).name==s+'.csv')
        assert sha(d.read(f))==run['raw_sha'][s]
        x=read(d,f,keep_default_na=False,dtype=str)
        x['msg']=x.pop('payload').map(json.loads)
        x['key']=x.msg.map(lambda a:tuple((m['side'],m['text']) for m in a))
        parts['oof' if s=='train' else s]=x
    t,va,te=parts.values()
    for col in ('chat_id','key'):
        t=t[t.groupby(col,sort=False).target.transform('nunique')==1].drop_duplicates(col)
    t=t[~t.key.isin(va.key)&~t.chat_id.isin(va.chat_id)].copy()
    t['fold']=-1
    for k,(_,ii) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(t,t.vertical+'_'+t.target.ne(N).astype(str))):
        t.iloc[ii,t.columns.get_loc('fold')]=k
    va['fold']=-1
    te['fold']=-2
    parts={s:df.set_index('chat_id',verify_integrity=True) for s,df in zip(('oof','val','test'),(t,va,te))}
    assert [len(x) for x in parts.values()]==[19860,3621,3349]
    key=[run['raw_sha'],42,5,[(s,list(x.index)) for s,x in zip(['train','val','test'],parts.values())],t.fold.tolist()]
    fingerprint=sha(json.dumps(key,ensure_ascii=False,sort_keys=True,default=str).encode())[:20]
    assert fingerprint==g4_choice['split']
    print('Подтверждён ключ G4',fingerprint)
    names=list(choice['variants'])
    short={n:(n.split(' ')[0] if n.startswith(('W ','S ','E1 ','E2 ')) else n) for n in names}
    assert len(set(short.values()))==len(names)
    preds={s:{} for s in parts}
    states={s:{} for s in ('oof','val')}
    for s,ds in zip(states,('train','val')):
        df=parts[s]
        b=read(z4,'states_'+ds+'.csv')
        assert (b.vertical.values==df.vertical.values).all() and (b.fold.values==df.fold.values).all()
        states[s]['B5']=b.B5.values.astype(int)
        assert np.array_equal(np.isin(b.B5,[2,3,4]),df.target.ne(N))
    all6=read(z6,ids['all_predictions.csv.gz'],compression='gzip',dtype={'chat_id':str},keep_default_na=False)
    assert not all6.duplicated(['variant','split','chat_id']).any()
    assert len(all6)==sum(map(len,parts.values()))*len(names)
    for (n,s),g in all6.groupby(['variant','split'],sort=False):
        df=parts[s]
        a=g.set_index('chat_id').loc[df.index].copy()
        assert a.vertical.equals(df.vertical) and np.array_equal(a.fold,df.fold)
        a['score']=pd.to_numeric(a.score,errors='coerce')
        preds[s][short[n]]=a
        assert (a.pred!='').all()
        if s!='test':
            ss=state(df.target,a.pred)
            assert np.array_equal(ss,a.state.astype(float).values)
            states[s][short[n]]=ss
    select=read(z6,ids['predictions.csv'],dtype=str,keep_default_na=False)
    for s in parts:
        a=select.loc[select.split==s].set_index('chat_id').loc[parts[s].index]
        assert a.pred.equals(preds[s][short[winner]].pred)
    a=read(z6,ids['answer.csv'],dtype=str,keep_default_na=False)
    assert list(a)==['chat_id','target_price'] and a.chat_id.is_unique and len(a)==3349
    assert np.array_equal(a.chat_id,te.chat_id) and a.target_price.ne('').all()
    assert np.array_equal(a.target_price.values,preds['test'][short[winner]].pred)
    assert all(p==N or (p.strip()==p and not p.endswith('?') and any(p in m['text'] and not m['side'] for m in ms)) for p,ms in zip(a.target_price,te.msg))
    with zipfile.ZipFile(io.BytesIO(z6.read(ids['avito_g6_results.zip']))) as zp:
        assert zp.testzip() is None and zp.read('answer.csv')==z6.read(ids['answer.csv'])
        for n in zp.namelist():
            assert zp.read(n)==z6.read(ids[Path(n).name])
    rawtables=pd.concat(parts.values())
    assert rawtables.index.is_unique
    rawindex={k:i for i,k in enumerate(rawtables.index)}
    cam=read(z6,ids['candidate_scores.csv.gz'],compression='gzip',dtype={'chat_id':str})
    cam['raw']=[rawtables.at[c,'msg'][m]['text'][a:b] for c,m,a,b in cam[['chat_id','msg_i','start','end']].itertuples(index=False,name=None)]
    assert all(not rawtables.at[c,'msg'][m]['side'] for c,m in cam[['chat_id','msg_i']].itertuples(index=False,name=None))
    cam['hit']=cam.raw.eq(cam.chat_id.map(rawtables.target))
    print('OK',run['profile'],run['scheme'],len(names),'вариантов',len(all6),'строк предсказаний, кандидатов',len(cam),'test',len(a),int(a.target_price.ne(N).sum()),'цен')
    print('Победитель',winner,choice['variants'][winner]['recipe'])
    return parts,preds,states,cam

def compare_all():
    metrics=[]; full=[]; checks=[]; folds=[]
    original=read(z6,ids['variants.csv']).set_index('вариант')
    for s in states:
        v=parts[s].vertical.to_numpy()
        for name,st in states[s].items():
            f=metric(st,v)
            m={vert:val for vert,val in zip(V,f)}
            metrics.append(dict(split=s,variant=name,macro=f.mean(),**m,errors=np.isin(st,[1,2,3]).sum()))
            for z in V:
                full.append(dict(split=s,variant=name,vertical=z,**detail(st[v==z])))
            if s=='oof':
                for fold in range(5):
                    mask=parts[s].fold.to_numpy()==fold
                    t=metric(st[mask],v[mask])
                    folds.append(dict(fold=fold,variant=name,macro=t.mean(),**dict(zip(V,t))))
        for n in names:
            m=metric(states[s][short[n]],v).mean()
            assert abs(m-original.at[n,('OOF' if s=='oof' else 'val')])<.0000501
        pairs=[('B5','E2'),('B5','V3'),('V1','V2'),('V2','Q'),('V2','N'),('V2','QN'),('QN','V3'),('V3','V3+'),('V2','V3+'),('V2','E2'),('V3+','E2'),('V3+','S'),('V3+','Без S2'),('V0','V1')]
        for old,new in pairs:
            checks.extend([dict(split=s,base=old,variant=new,**r) for r in paired(states[s][old],states[s][new],v)])
    m=save(metrics,'metrics')
    print(m.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
    save(full,'counts')
    c=save(checks,'paired')
    f=save(folds,'by_fold')
    print(f[f.variant.isin(['B5','E2'])].round(5).to_string(index=False))
    print(c[(c.vertical=='macro') | ((c.base=='B5')&(c.variant=='E2'))].round(5).to_string(index=False))
    return m,c,f

def select_threshold(top,y,vert,scope=None):
    raw=top.top_raw.to_numpy()
    score=top.score.to_numpy()
    defined=np.isfinite(score)
    values=score[defined]
    cuts=np.unique(np.r_[np.quantile(values,np.linspace(0,1,101)),np.nextafter(values.max(),np.inf)])
    accept=(score[:,None]>=cuts)
    exact=(raw==np.asarray(y))[:,None]
    f=np.zeros(len(cuts))
    for z in scope or V:
        m=vert==z
        f+=2*(accept[m]&exact[m]).sum(0)/np.maximum(accept[m].sum(0)+(np.asarray(y)[m]!=N).sum(),1)
    return float(cuts[f.argmax()])

def modes(t,y,v):
    c=select_threshold(t,y,v)
    h={z:select_threshold(t[v==z],y[v==z],v[v==z],[z]) for z in V}
    return {'global':dict.fromkeys(V,c),'vertical':h,'shrink':{z:(h[z]+c)/2 for z in V}}
def choose(top,v,cut):
    return np.where(top.score.values>=pd.Series(v).map(cut).values,top.top_raw.values,N)

def threshold_checks():
    rows=[]; base=read(z6,ids['thresholds.csv'])
    t=parts['oof']
    va=parts['val']
    v,y,fold=t.vertical.to_numpy(),t.target.to_numpy(),t.fold.to_numpy()
    for name in names:
        n=short[name]
        r=preds['oof'][n]
        dt=modes(r,y,v)
        allcuts={k:modes(r[fold!=k],y[fold!=k],v[fold!=k]) for k in range(5)}
        for mode,cut in dt.items():
            po=np.full(len(r),N,object)
            for k,ct in allcuts.items():
                m=fold==k
                po[m]=choose(r[m],v[m],ct[mode])
            st=state(y,po)
            rbase=base[(base.variant==name)&(base['mode']==mode)].iloc[0]
            assert abs(metric(st,v).mean()-rbase.oof)<1e-8
            for z in V:
                assert abs(cut[z]-rbase[z])<1e-7
            pv=choose(preds['val'][n],va.vertical,cut)
            if mode==choice['variants'][name]['mode']:
                assert np.array_equal(po,preds['oof'][n].pred) and np.array_equal(pv,preds['val'][n].pred)
                assert np.array_equal(choose(preds['test'][n],parts['test'].vertical,cut),preds['test'][n].pred)
            xs=state(va.target,pv)
            f=metric(xs,va.vertical.to_numpy())
            rows.append(dict(variant=n,mode=mode,selected=mode==choice['variants'][name]['mode'],
                             oof=metric(st,v).mean(),val=f.mean(),**dict(zip(V,f)),**{'cut_'+z:cut[z] for z in V}))
    table=save(rows,'thresholds_replayed')
    print('Режимы порога',table[table.variant.isin(['V3','V3+','E2'])].round(5).to_string(index=False))
    return table

def errors_and_coverage():
    cover=[]; detail_rows=[]; transition=[]; abstain=[]; examples=[]; gained=[]; data_drift=[]
    for s,x in parts.items():
        v=x.vertical.values
        pred=preds[s]['E2']
        c=cam[cam.split==('train' if s=='oof' else s)]
        ch=c.groupby('chat_id').size().reindex(x.index,fill_value=0)
        new=c[c.from_span==1]
        new_map=set(zip(new.chat_id,new.raw))
        used=np.array([(k,r) in new_map for k,r in zip(x.index,pred.pred)])
        for vert in V+['macro']:
            m=v==vert if vert!='macro' else np.ones(len(x),bool)
            data_drift.append(dict(split=s,vertical=vert,chats=m.sum(),with_candidate=sum(m&ch.gt(0)),
                    base_with_new=sum(m&x.index.isin(new.chat_id)),e2_prices=sum(m&pred.pred.ne(N)),
                    use_new=sum(m&used),e2_rate=pred.pred.ne(N)[m].mean(),
                    changed_vs_v3=sum(m&pred.pred.ne(preds[s]['V3'].pred))))
        if s=='test': continue
        y=x.target.values
        b5=states[s]['B5']
        e2=states[s]['E2']
        pos=y!=N
        has=x.index.isin(c.loc[c.hit,'chat_id'])
        has0=x.index.isin(c.loc[c.hit & c.from_span.eq(0),'chat_id'])
        first=pred.top_raw.values==y
        found=has&~has0
        correct=(e2==4)
        low=(e2==2)&first
        all_new=~x.index.isin(c.loc[c.from_span.eq(0),'chat_id'])
        one=pd.Series([any(not a['side'] and val in a['text'] for a in ms) if val!=N else False for val,ms in zip(y,x.msg)]).to_numpy()
        tags={'extra':e2==1,'no_exact_candidate':pos&~has,'wrong_top':pos&has&~first,'correct_top_rejected':low}
        assert np.array_equal(sum(q.astype(int) for q in tags.values()),np.isin(e2,[1,2,3]).astype(int))
        for z in V+['macro']:
            m=v==z if z!='macro' else np.ones(len(x),bool)
            cnt=lambda t:int((m&t).sum())
            cover.append(dict(split=s,vertical=z,positives=cnt(pos),base=cnt(has0),expanded=cnt(has),new_rows=new.vertical.eq(z).sum() if z!='macro' else len(new),
                     new_chats=cnt(found),new_picked=cnt(used),new_correct=cnt(used&correct),new_wrong=cnt(used&~correct),
                     available_missed=cnt(found&~correct),unique_gain_over_v3=cnt(used&correct&(states[s]['V3']!=4)),
                     target_absent_in_buyer=cnt(pos&~one),perfect_candidate_f1=2*cnt(has)/(cnt(pos)+cnt(has))))
            assert cnt(has&~has0&correct)==cnt(used&correct)
            d=dict(split=s,vertical=z,errors=cnt(np.isin(e2,[1,2,3])),**{n:cnt(t) for n,t in tags.items()},
                   corrected_old=cnt(has0&correct&(states[s]['V3']!=4)),lost_b5=cnt(np.isin(b5,[0,4])&np.isin(e2,[1,2,3])))
            detail_rows.append(d)
            for a in range(5):
                for b in range(5):
                    if cnt((b5==a)&(e2==b)):
                        transition.append(dict(split=s,vertical=z,b5_state=a,e2_state=b,count=cnt((b5==a)&(e2==b))))
            for va in ['V3+','Без S2','E1','E2','S']:
                ps=preds[s][va].pred.values
                picked=np.array([(k,r) in new_map for k,r in zip(x.index,ps)])
                gained.append(dict(split=s,vertical=z,variant=va,new_chosen=cnt(picked),correct=cnt(picked&(ps==y)),
                                   extra=cnt(picked&~pos),wrong=cnt(picked&pos&(ps!=y)),
                                   if_no_new=cnt(picked&(states[s]['V3']==4))))
        # Для всей выборки F1 усредняем по четырём категориям. Количества суммируются.
        cover[-1]['perfect_candidate_f1'] = np.mean([r['perfect_candidate_f1'] for r in cover[-5:-1]])
        score=pred.score.values
        for vert in V:
            m=v==vert
            for l,r in [(0,.05),(.05,.1),(.1,.15),(.15,.20),(.20,.30),(.30,.42225973706490577),(.42225973706490577,.55),(.55,.75),(.75,.9),(.9,1.00001)]:
                q=m&(score>=l)&(score<r)
                abstain.append(dict(split=s,vertical=vert,score_lo=l,score_hi=r,n=int(q.sum()),correct_top=int((q&first).sum()),gold_none=int((q&~pos).sum()),wrong_price=int((q&pos&~first).sum())))
        for t in range(len(x)):
            if e2[t] not in [1,2,3]: continue
            examples.append(dict(split=s,vertical=v[t],row_in_clean_split=t+1,fold=x.fold.iloc[t],b5=int(b5[t]),e2=int(e2[t]),
                              error_type=next(n for n,tag in tags.items() if tag[t]),score=score[t],candidate_count=int(ch.iloc[t]),
                              new_gold=bool(found[t]),gold_in_buyer_text=bool(one[t])))
    cov=save(cover,'coverage_and_gain')
    er=save(detail_rows,'error_origins')
    save(transition,'transitions')
    save(examples,'error_index')
    save(abstain,'score_by_bucket')
    sel=save(gained,'selected_additions')
    drift=save(data_drift,'output_stats')
    print(cov.round(4).to_string(index=False));print(er.to_string(index=False))
    print(drift[drift.split=='test'].to_string(index=False))
    return cov,er

def alternatives():
    rows=[]; boot=[]
    for s in ['oof','val']:
        d=parts[s]
        b,e=states[s]['B5'],states[s]['E2']
        v=d.vertical.to_numpy()
        x=preds[s]['E2']
        for zzz in [V[:3],['Transport'],V[:2],['Transport','Realty']]:
            seq=np.where(np.isin(v,zzz),e,b)
            name='E2 '+'+'.join(zzz)
            rows.append(dict(split=s,variant=name,macro=metric(seq,v).mean(),**dict(zip(V,metric(seq,v)))))
            rec=paired(b,seq,v,n=30000)[-1]
            boot.append(dict(split=s,variant=name,**rec))
        svc=v=='Services'
        for val in [0,.025,.05,.075,.1,.125,.14,.15,.175,.2,.225,.25,.275,.3,.325,.35,.375,.4,.42225973706490577,.45,.5,.55,.6,.7,.8,.9]:
            st=state(d.target,np.where(x.score.values>=val,x.top_raw.values,N))
            r=detail(st[svc])
            rows.append(dict(split=s,variant='E2 fixed Services',cut=val,macro=metric(np.where(svc,st,e),v).mean(),Services=r['f1'],P=r['P'],C=r['C'],extra=r['extra'],miss=r['miss'],wrong=r['wrong']))
    a=save(rows,'sensitivity')
    print(save(boot,'hybrid_deltas').round(5).to_string(index=False))
    print(a[a.cut.isin([.1,.14,.15,.2,.25,.3,.35,.4,.42225973706490577,.5])].round(4).to_string(index=False))

def verify_e2():
    comps=[short[n] for n in choice['variants'][winner]['recipe'][1]]
    rows=[]
    for s,v in preds.items():
        top=[v[m] for m in comps]
        ref=v['E2']
        out=pd.concat([p[p.top_raw!=''][['top_raw','score']].reset_index() for p in top],ignore_index=True)
        agg=out.groupby(['chat_id','top_raw'],sort=False).score.sum().div(len(top)).reset_index()
        best=agg.sort_values('score',kind='stable').drop_duplicates('chat_id',keep='last').set_index('chat_id').reindex(ref.index)
        assert np.array_equal(best.top_raw.fillna(''),ref.top_raw)
        assert np.allclose(best.score,ref.score,equal_nan=True)
        for i,k in enumerate(comps):
            a=v[k]
            for j in range(i+1,len(comps)):
                b=v[comps[j]]
                rows.append(dict(split=s,first=k,second=comps[j],diff_pred=int((a.pred!=b.pred).sum()),
                            diff_top=int((a.top_raw!=b.top_raw).sum()),score_corr=a.score.corr(b.score)))
    print(save(rows,'voters').round(5).to_string(index=False))

NUM_WORD = (r"(?:полтора|полторы|пол|один|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|пятнадцать|"
            r"двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|"
            r"четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тысяч[уаи]?|тыщ[уи]?|миллион(?:а|ов)?|"
            r"лям(?:а|ов)?|лимон(?:а|ов)?|сотк[уаи]|сотен|сотни)")
WORDS = re.compile(rf"(?<![а-яё]){NUM_WORD}(?:[ \u00a0-]+{NUM_WORD})*(?:[ \u00a0]+(?:рублей|рубля|руб|р))?(?![а-яё])", re.I)
BIG_WORD = re.compile(r"тысяч|тыщ|миллион|лям|лимон|сотк|сотен|сотни|полтор", re.I)
TR_DOT = re.compile(r"\.\s*[рp]\.$", re.I)
SERVICE = re.compile(r"<[^<>\n]{1,120}>|\\u[0-9a-fA-F]{4}|\\U[0-9a-fA-F]{8}")

def span_top(model):
    frames=[]
    train_fold=parts['oof'].fold.to_dict()
    for k in range(5):
        n=next(p for p in ids if p.startswith(model+'_f'+str(k)+'_') and p.endswith('json.gz'))
        scores=json.loads(gzip.decompress(z6.read(ids[n])))['out']
        assert all(i in rawindex and (i not in train_fold or train_fold[i]==k) for i in scores)
        frames.append(scores)
    rows=[]
    for c,ms in rawtables.msg.items():
        d=[f[c] for f in frames if c in f and f[c]]
        if not d: continue
        if c in train_fold:
            assert len(d)==1
            top=d[0][:2]
        else:
            dictionaries=[{(m,a,b):float(val) for m,a,b,val in L} for L in d]
            keys={key for dic in dictionaries for key in dic}
            fallback=[min(dic.values())-1 for dic in dictionaries]
            scores=[(*key,sum(dic.get(key,lo) for dic,lo in zip(dictionaries,fallback))/len(d)) for key in keys]
            top=sorted(scores,key=lambda item:-item[3])[:2]
        for j,(m,a,b,s) in enumerate(top):
            assert not ms[m]['side']
            rows.append((c,j,m,a,b,ms[m]['text'][a:b],s))
    return pd.DataFrame(rows,columns=['chat_id','rank','msg_i','start','end','top_raw','score'])

def simple_test(name,table):
    result=[]
    d=parts['oof'];va=parts['val']
    v=d.vertical.values;y=d.target.values;fold=d.fold.values
    tr=table.reindex(d.index)
    val=table.reindex(va.index)
    cut=modes(tr,y,v)
    alt={i:modes(tr[fold!=i],y[fold!=i],v[fold!=i]) for i in range(5)}
    for mode,c in cut.items():
        po=np.full(len(y),N,dtype=object)
        for i in range(5):
            m=fold==i
            po[m]=choose(tr[m],v[m],alt[i][mode])
        so=state(y,po)
        fo=metric(so,v)
        pv=choose(val,va.vertical,c)
        sv=state(va.target,pv)
        fv=metric(sv,va.vertical.values)
        result.append(dict(variant=name,mode=mode,oof=fo.mean(),val=fv.mean(),**dict(zip(V,fv)),
                           top_correct_val=int(val.top_raw.eq(va.target).sum()),price_count_val=int((pv!=N).sum()),
                           **{'oof_'+z:m for z,m in zip(V,fo)}))
    return result

def decompose():
    alt=[];tops={}
    base=cam[cam.from_span==0]
    for model in ['JL','JM','CR','tfidf']:
        col=('s_'+model) if model!='tfidf' else model
        assert np.isfinite(base[col]).all()
        best=base.sort_values(col,ascending=False,kind='stable').drop_duplicates("chat_id").set_index('chat_id')
        top=best[['raw',col]].rename(columns={'raw':'top_raw',col:'score'})
        alt+=simple_test(model,top)
    for model in ['Q2','N3']:
        top=span_top(model)
        tops[model]=top
        alt+=simple_test(model,top[top['rank']==0].set_index('chat_id')[['top_raw','score']])
    t=pd.DataFrame(alt)
    t['selected']=t.groupby('variant').oof.transform('max').eq(t.oof)
    save(t,'individual')
    print(t[t.selected].round(5).to_string(index=False))
    pool=[]
    for s,sp in parts.items():
        base_c=set(zip(base.chat_id,base.raw))
        current=set(zip(cam.chat_id,cam.raw))-base_c
        price=set(zip(sp.index,sp.target)) if s!='test' else set()
        cand_by_model={}
        for model,top in tops.items():
            for n in (1,2):
                out=set()
                for cid,k,mi,a,b,r,sc in top.itertuples(index=False,name=None):
                    if k>=n or cid not in sp.index or sc < -3 or (cid,r) in base_c: continue
                    if r!=r.strip() or r.endswith('?') or '\n' in r or len(r)>40 or SERVICE.search(r): continue
                    if re.search(r'\d',r) or WORDS.search(r):out.add((cid,r))
                cand_by_model[model,n]=out
        for n in (1,2):
            pair=cand_by_model['Q2',n] | cand_by_model['N3',n]
            if n==1:
                real={i for i in current if i[0] in sp.index}
                assert pair==real,('comparison',len(pair),len(real),len(pair-real),len(real-pair))
            for nm,group in [('Q2',cand_by_model['Q2',n]),('N3',cand_by_model['N3',n]),('both',pair)]:
                for z in V+['all']:
                    idx=set(sp.index[sp.vertical==z]) if z!='all' else set(sp.index)
                    curr={a for a in group if a[0] in idx}
                    pool.append(dict(split=s,top=n,model=nm,vertical=z,added=len(curr),gold=len(price&curr) if s!='test' else np.nan))
    p=save(pool,'span_pools')
    print(p[p.vertical=='all'].to_string(index=False))

def ceilings():
    results=[]
    for s in ['oof','val']:
        d=parts[s]
        b=states[s]['B5'];e=states[s]['E2']
        v=d.vertical.values
        y=d.target.values
        top=preds[s]['E2'].top_raw.values
        hit=d.index.isin(cam.loc[cam.hit,'chat_id'])
        bx=np.where(np.isin(b,[0,4])|np.isin(e,[0,4]),np.where(y==N,0,4),np.where((b==2)|(e==2),2,b))
        for test,scenario in [('E2',e),('B5',b),
            ('perfect_choice_B5_E2',bx),
            ('E2_fix_coverage',np.where((y!=N)&~hit,4,e)),
            ('E2_fix_rejected_correct_top',np.where((e==2)&(top==y),4,e)),
            ('E2_fix_false_prices',np.where(e==1,0,e)),
            ('E2_fix_wrong_top',np.where((top!=y)&hit,4,e)),
            ('E2_perfect_accept_reject',state(y,np.where(top==y,top,N)))]:
            p=metric(scenario,v)
            results.append(dict(split=s,scenario=test,macro=p.mean(),**dict(zip(V,p))))
    print(save(results,'upper_bounds').round(5).to_string(index=False))

def fast_stack(export=False):
    """Проверяем простую калибровку отдельных оценок на готовых OOF-прогнозах."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    c=cam.copy()
    p=parts['oof']
    fold=c.fold.values
    c['is_new']=c.from_span.astype(float)
    inputs=['s_JL','s_JM','s_CR','sp_Q2_exact','sp_N3_exact']
    more=['tfidf','sp_Q2_dig','sp_N3_dig','sp_Q2_ovl','sp_N3_ovl','sp_Q2_top','sp_N3_top','sp_Q2_istop','sp_N3_istop','is_new']
    for col in inputs+['tfidf']:
        gap=col+'_distance'
        c[gap]=c.groupby("chat_id")[col].transform("max")-c[col]
        more.append(gap)
    for v in V:
        c['v'+v]=(c.vertical==v).astype(float)
        more.append('v'+v)
    aux=[]
    for n in ('E2','S','Q','N','V2','V3'):
        a=pd.concat([preds[s][n] for s in parts])
        same=c.raw.eq(c.chat_id.map(a.top_raw))
        c[n+'_top']=same.astype(float)
        prob=c.chat_id.map(a.score).fillna(0)
        c[n+'_p']=np.where(same,prob,0.)
        c[n+'_logit']=np.where(same,np.log((prob+.001)/(1.001-prob)),0.)
        aux.extend([n+'_p',n+'_top',n+'_logit'])
    dsc={'LR5':(inputs,False),'LRfull':(inputs+more,False),
         'LRreject':(inputs+more+aux,True),'LRrank':(inputs+more+aux,False)}
    rows=[];stat=[]
    candidates={}
    for name,(features,only_1) in dsc.items():
        ix=np.ones(len(c),bool) if not only_1 else c.E2_top.eq(1).to_numpy()
        X=c[features].to_numpy(dtype=float)
        y=c.hit.astype(int).to_numpy()
        score=np.zeros(len(c))
        for k in range(5):
            fit=ix&(fold>=0)&(fold!=k)
            pred=ix&((fold==k)|(fold<0))
            clf=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                              LogisticRegression(C=.1,max_iter=500,random_state=42))
            clf.fit(X[fit],y[fit])
            score[pred]+=clf.predict_proba(X[pred])[:,1]/np.where(fold[pred]<0,5.,1.)
        w=c.loc[ix,['chat_id','raw']].assign(score=score[ix])
        w=w.sort_values('score',kind='stable',ascending=False).drop_duplicates('chat_id').set_index('chat_id').rename(columns={'raw':'top_raw'})
        candidates[name]=w
    for name,w in list(candidates.items())+list(extras_lr(candidates['LR5']).items()):
        trial=simple_test(name,w)
        rows+=trial
        pick=max(trial,key=lambda x:x['oof'])
        mode=pick['mode']
        toptrain=w.reindex(p.index); v=p.vertical.to_numpy(); ytr=p.target.to_numpy()
        outs=np.full(len(p),N,object)
        for k in range(5):
            m=(p.fold==k).to_numpy()
            cuts=modes(toptrain[~m],ytr[~m],v[~m])[mode]
            outs[m]=choose(toptrain[m],v[m],cuts)
        cut=modes(toptrain,ytr,v)[mode]
        if export:
            df=parts['test']
            test_values=choose(w.reindex(df.index),df.vertical,cut)
            assert all(p==N or (p.strip()==p and not p.endswith('?') and any(p in m['text'] and not m['side'] for m in ms)) for p,ms in zip(test_values,df.msg))
            folder=dest/'experimental'
            folder.mkdir(exist_ok=True)
            out_df=pd.DataFrame({'chat_id':df.index,'target_price':test_values})
            out_df.to_csv(folder/(name+'.csv'),index=False)
            check=pd.read_csv(folder/(name+'.csv'),dtype=str,keep_default_na=False)
            assert check.to_dict('list')==out_df.to_dict('list')
        for s in ['oof','val']:
            df=parts[s]
            out=outs if s=='oof' else choose(w.reindex(df.index),df.vertical,cut)
            z=state(df.target,out)
            assert abs(metric(z,df.vertical.values).mean()-pick[s])<1e-8
            for b in ['E2','B5']:
                for r in paired(states[s][b],z,df.vertical.values,n=20000):
                    stat.append(dict(split=s,base=b,variant=name,**r))
    t=pd.DataFrame(rows)
    t['selected']=t.groupby('variant').oof.transform('max').eq(t.oof)
    save(t,'posthoc_lr')
    u=save(stat,'posthoc_paired')
    print(t[t.selected].round(5).to_string(index=False))
    print(u[(u.vertical=='macro')&(u.base=='E2')].round(5).to_string(index=False))

def vote_lr(e,l,w):
    # Ровно по одной строке от E2 и LR5. При несовпадении голоса не суммируются.
    e=e.reindex(rawtables.index)
    l=l.reindex(rawtables.index)
    a=e.score.fillna(0)*w
    b=l.score.fillna(0)*(1-w)
    r=np.where(a>=b,e.top_raw,l.top_raw)
    score=np.where(e.top_raw==l.top_raw,a+b,np.maximum(a,b))
    return pd.DataFrame({'top_raw':r,'score':np.where(score<=0,np.nan,score)},index=rawtables.index)

def extras_lr(lr):
    e=pd.concat([preds[s]['E2'] for s in parts])
    add={}
    for wa,wb in [(1,1),(2,1),(1,2)]:
        add[f'E2_LR5_{wa}_{wb}']=vote_lr(e,lr,wa/(wa+wb))
    return add

def simulate_coverage():
    tr=read(z6,ids['training.csv'])
    assert len(tr)==25 and not tr.duplicated(['model','fold']).any()
    assert tr.attempt.eq(1).all()
    vals=[]
    for model,sub in tr.groupby('model'):
        vals.append(dict(model=model,n_folds=len(sub),mean_seconds=sub.sec.mean(),
                         total_gpu_min=sub.sec.sum()/60,skipped=sub.skipped.sum(),peak_gib=sub.peak_gib.max()))
    save(vals,'training_summary')
    for s,sp in parts.items():
        if s=='test':continue
        obs=states[s]['E2']
        for k,r in read(z6,ids["breakdown.csv"]).query('split == @s').iterrows():
            pred=detail(obs[sp.vertical.values==r.vertical])
            for v in ['P','T','C','extra','miss','wrong','errors']:
                assert int(pred[v])==int(r[v])
    print("Контрольные суммы, метрики, разбиения и тестовые ответы проверены")

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--g4',required=True)
    p.add_argument('--g6',required=True)
    p.add_argument('--output',default='g6_tables')
    p.add_argument('--export',action='store_true',help='Дополнительно сохранить экспериментальные прогнозы test')
    a=p.parse_args()
    export=vars(a).pop('export')
    prepare(**vars(a))
    compare_all()
    verify_e2()
    threshold_checks()
    errors_and_coverage()
    alternatives()
    ceilings()
    decompose()
    fast_stack(export)
    simulate_coverage()

if __name__=='__main__':
    cli()
