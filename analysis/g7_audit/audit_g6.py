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

def vote_lr(e,l,w):
    # Ровно по одной строке от E2 и LR5. При несовпадении голоса не суммируются.
    e=e.reindex(rawtables.index)
    l=l.reindex(rawtables.index)
    a=e.score.fillna(0)*w
    b=l.score.fillna(0)*(1-w)
    r=np.where(a>=b,e.top_raw,l.top_raw)
    score=np.where(e.top_raw==l.top_raw,a+b,np.maximum(a,b))
    return pd.DataFrame({'top_raw':r,'score':np.where(score<=0,np.nan,score)},index=rawtables.index)

