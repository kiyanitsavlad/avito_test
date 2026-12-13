"""Проверка результатов Авито G7 и повторное обучение лёгких моделей на кешах.

Распаковывать входные архивы или запускать код из них не нужно.
Прогнозы на неизвестном test используются только для анализа расхождений.
"""
import os
for lib in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[lib]='2'
from pathlib import Path
import numpy as np
import pandas as pd
import argparse, csv, gzip, hashlib, io, json, zipfile, re, itertools
import audit_g6 as a
from audit_g6 import V, N, metric, state, detail, paired, modes, choose, save
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from scipy.stats import spearmanr
S=['oof','val','test']
TAGS=['V1','R0','R1','R2','R3','R4','W','S','H_big','H_small','H_deep','E1','E2','FINAL']
ENC=['JL','JM','CR','CRm','JC','FC','T2','JL2','JM2']
QA=['Q2','N3','Q2b','QL','XQ']
FIVE=['s_JL','s_JM','s_CR','sp_Q2_exact','sp_N3_exact']
def datafile(name):
    return z.read(keys[name])
def report(name,**kw):
    return pd.read_csv(io.BytesIO(datafile(name)),**kw)
def file_sha(b):
    return hashlib.sha256(b).hexdigest()
def raw_cut(x):
    return [a.rawtables.at[c,'msg'][m]['text'][i:j] for c,m,i,j in x[['chat_id','msg_i','start','end']].itertuples(index=False,name=None)]
def mark(p):
    return state(y,p)
def metrics(st,s):
    i=idx[s]
    f=metric(st[i],v[i])
    return {'macro':f.mean(),**dict(zip(V,f))}
def counts(st,s):
    return detail(st[idx[s]])
def desc(n):
    return next((k for k,val in tags.items() if val==n),n)
def start(infile,g4,g6,g7,out,first=None,lr5=None):
    global z,keys,run,choice,tags,orig,allp,cat,idx,y,v,fold,X,OO,VA,TE,frames,answer,truth,tab,first_pred,models
    a.prepare(infile,g4,g6,out)
    z=zipfile.ZipFile(g7)
    assert z.testzip() is None
    keys={Path(n).name:n for n in z.namelist()}
    assert len(keys)==len(z.namelist())
    with zipfile.ZipFile(io.BytesIO(datafile('avito_g7_results.zip'))) as inside:
        assert inside.testzip() is None
        for n in inside.namelist():
            assert inside.read(n)==datafile(Path(n).name)
    run=json.loads(datafile('run.json'))
    choice=json.loads(datafile('choice.json'))
    assert run['raw_sha']==a.run['raw_sha'] and run['sample'] is None
    assert all(file_sha(datafile(k))==v0 for k,v0 in run['workers'].items())
    assert all(run[k]==choice[k] for k in ['submit','choice','top'])
    tab=report('variants.csv',keep_default_na=False)
    assert len(tab)==45
    tags=dict(zip(choice['variants'],TAGS,strict=True))
    assert [k.split()[0] for k in tags]==[x.split('_')[0] for x in TAGS]
    assert [k for k in tab['вариант']][:14]==list(tags)
    print('Профиль',run['profile'],run['hours'],'часа. Вариантов',len(tab),'полные ответы',len(tags))
    X=a.rawtables.copy()
    X.index.name='chat_id'
    X['split']=np.repeat(S,[len(t) for t in a.parts.values()])
    idx={s:X.split.values==s for s in S}
    OO,VA,TE=idx.values()
    y=X.target.fillna('').to_numpy()
    v=X.vertical.to_numpy()
    fold=X.fold.to_numpy()
    assert X.index.is_unique and not set(X[OO].key)&set(X[VA].key)
    for k,row in report('folds.csv').iterrows():
        assert row.fold==k and (fold==k).sum()==row.valid_train and (OO&(fold!=k)).sum()==row.train
        assert row.val_in_train==0
    orig=report('all_predictions.csv.gz',compression='gzip',dtype={'chat_id':str},keep_default_na=False,low_memory=False)
    assert len(orig)==len(X)*len(tags) and not orig.duplicated(['variant','chat_id']).any()
    assert set(orig.variant)==set(tags)
    frames={};truth={};models={}
    for full,q in orig.groupby('variant',sort=False):
        n=tags[full]
        t=q.set_index('chat_id').loc[X.index].copy()
        t['score']=pd.to_numeric(t.score,errors='coerce')
        assert np.array_equal(t.vertical,v) and np.array_equal(t.split,X.split)
        assert np.array_equal(t.top_raw=='',t.score.isna()) and t.pred.ne('').all()
        assert np.all(t.pred.eq(N)|t.pred.eq(t.top_raw))
        states=mark(t.pred.to_numpy())
        assert np.array_equal(states[~TE],t.state[~TE].astype(float)) and t.state[TE].eq('').all()
        frames[n]=t[['top_raw','score','pred']].copy()
        models[n]=choice['variants'][full]['mode']
        truth[n]=states
        rr=tab[tab['вариант']==full].iloc[0]
        for s,col in [('oof','OOF'),('val','val')]:
            f=metrics(states,s)
            assert abs(f['macro']-rr[col])<.000051
            if s=='val':
                assert all(abs(f[k]-rr['val '+k[:4]])<.000051 for k in V)
    sel=report('predictions.csv',dtype=str,keep_default_na=False).set_index('chat_id').loc[X.index]
    assert sel.variant.eq(run['submit']).all()
    assert sel.pred.equals(frames['FINAL'].pred)
    assert np.array_equal(sel.top_raw,frames['FINAL'].top_raw)
    for k in ['answer.csv']+[x for x,p in keys.items() if '/answers/' in p]:
        n='FINAL' if k=='answer.csv' else k.split('_')[0]
        f=report(k,dtype=str,keep_default_na=False)
        assert f.columns.tolist()==['chat_id','target_price'] and f.chat_id.is_unique
        assert np.array_equal(f.chat_id,X.index[TE])
        assert np.array_equal(f.target_price,frames[n].pred[TE])
    assert datafile('answer.csv')==datafile(next(k for k in keys if k.startswith('FINAL_')))
    truth['B5']=np.r_[a.states['oof']['B5'],a.states['val']['B5'],np.full(TE.sum(),-1)]
    old=pd.concat([a.preds[s]['E2'][['top_raw','score','pred']] for s in S]).loc[X.index]
    frames['G6_E2']=old
    truth['G6_E2']=mark(old.pred.values)
    first_pred=None
    if first is not None:
        p=pd.read_csv(first,dtype=str,keep_default_na=False).set_index('chat_id',verify_integrity=True).target_price
        assert set(p.index)==set(X.index[TE])
        first_pred=p.loc[X.index[TE]].values
    answer=lr5
    cat=report('candidate_scores.csv.gz',compression='gzip',dtype={'chat_id':str,'model_fold':str},low_memory=False)
    assert cat.groupby('cand')[['chat_id','msg_i','start','end']].nunique().max().max()==1
    assert not cat.duplicated(['cand','model_fold']).any()
    assert cat.chat_id.map(X.fold).eq(cat.fold).all() and cat.chat_id.map(X.vertical).eq(cat.vertical).all()
    assert cat.chat_id.map(X.split).replace({'oof':'train'}).eq(cat.split).all()
    assert cat[cat.fold>=0].model_fold.eq('own').all()
    assert cat[cat.fold<0].groupby('cand').model_fold.nunique().eq(5).all()
    cat['raw']=raw_cut(cat)
    assert all(not X.at[c,'msg'][m]['side'] for c,m in cat[['chat_id','msg_i']].itertuples(index=False,name=None))
    cat['hit']=cat.raw.eq(cat.chat_id.map(X.target))
    base=cat.drop_duplicates('cand')
    legal=set(zip(base.chat_id,base.raw))
    for k in TAGS:
        t=frames[k]
        assert all((c,p) in legal for c,p in t.top_raw[t.top_raw!=''].items())
        assert all(p.strip()==p and not p.endswith('?') for p in t.pred[TE])
    print('Проверено',len(orig),'прогнозов, кандидатов',len(base),'строк оценок',len(cat))
    # Ключи фиксируют позицию в сообщении, а не только совпадение цифр.
    key=['chat_id','msg_i','start','end']
    l6=a.cam[a.cam.from_span==0]
    assert set(map(tuple,l6[key].values))==set(map(tuple,base[key].values))
    print('Базовый пул G6 = G7:',len(l6),len(base))
    delta=report('delta.csv')
    for full in tab['вариант']:
        for sp in ['OOF','val']:
            s=sp.lower()
            q=delta[(delta.variant==full)&(delta.reference=='B5')&(delta.split==sp)]
            assert set(q.vertical)==set(V+['ALL'])
            assert abs(q.f1[q.vertical!='ALL'].mean()-q.f1[q.vertical=='ALL'].iat[0])<1e-8
            assert abs(q.f1[q.vertical=='ALL'].iat[0]-tab.loc[tab['вариант']==full,sp].iat[0])<.000051
            for r in q.itertuples():
                ix=idx[s] & ((v==r.vertical) if r.vertical!='ALL' else True)
                b=truth['B5'][ix]
                assert np.isin(b,[1,2,3]).sum()-r.fixed+r.broken==r.errors
                if full in tags:
                    t=truth[tags[full]][ix]
                    assert (np.isin(b,[1,2,3])&np.isin(t,[0,4])).sum()==r.fixed
                    assert (np.isin(t,[1,2,3])&np.isin(b,[0,4])).sum()==r.broken
    print('Сверены 45 сводок с delta и 14 комплектов прогнозов с эталонами')
    tr=report('training.csv')
    assert set(tr.model)==set(run['ready']) and len(tr)==80
    assert set(tr.groupby('model').fold.nunique())=={5}
    assert not tr.duplicated(['model','fold']).any()
    log=[datafile(n) for n in keys if n.startswith('LO_f') and n.endswith('.log')]
    assert len(log)==5 and all(b'Found an incompatible version of torchao' in it for it in log)
    stats=[]
    for name,q in tr.groupby('model'):
        assert sum(k.startswith(name+'_f') and k.endswith(('.pkl','.json.gz')) for k in keys)==5
        stats.append(dict(model=name,path=run['models'][name]['path'],source='G6' if q.source.eq('G6').all() else 'G7',
           n=len(q),gpu_min=q.sec.sum()/60,mean_sec=q.sec.mean(),peak_gib=q.peak_gib.max(),skipped=q.skipped.sum(),max_attempt=q.attempt.max()))
    save(stats,'resources')
    print('Новых GPU-часов по успешным фолдам',tr.sec[tr.source!='G6'].sum()/3600)
    return True

# Пороги. На обучающих чатах порог каждого фолда получаем по другим четырём фолдам.
def candidate_modes(frame):
    q=frame.loc[OO]
    pred={}
    cuts=modes(q,y[OO],v[OO])
    cc=[modes(frame.loc[OO&(fold!=k)],y[OO&(fold!=k)],v[OO&(fold!=k)]) for k in range(5)]
    for mode,c in cuts.items():
        co=np.array([c[key] for key in v])
        for k,r in enumerate(cc):
            m=(fold==k)
            co[m]=[r[mode][key] for key in v[m]]
        po=np.where(frame.score.to_numpy()>=co,frame.top_raw.to_numpy(),N)
        st=mark(po)
        pred[mode]=dict(po=po,cuts=c,cvcut=co,st=st,oo=metrics(st,'oof'),va=metrics(st,'val'))
    return pred

def replay(n,frame,verify=False,force=None):
    if verify:
        frame=frames[n]
    frame=frame.reindex(X.index).copy()
    frame['top_raw']=frame.top_raw.fillna('')
    pred=candidate_modes(frame)
    pick=force or (models[n] if verify else max(pred,key=lambda k:pred[k]['oo']['macro']))
    ans=pred[pick]
    for k,obj in pred.items():
        po=obj['po']
        row=dict(model=n,mode=k,chosen=k==pick,oof=obj['oo']['macro'],val=obj['va']['macro'],
                **{c:obj['va'][c] for c in V},**{'oof_'+c:obj['oo'][c] for c in V},
                **{'cut_'+c:obj['cuts'][c] for c in V},prices_test=(po[TE]!=N).sum())
        if verify:
            r=thr0.loc[(desc(n),k)]
            row['delta_cut']=max(abs(row['cut_'+z]-r[z]) for z in V)
            row['delta_oof']=row['oof']-r.oof
            row['diff_oof']=int((po[OO]!=frame.pred.values[OO]).sum())
            row['diff_val']=int((po[VA]!=frame.pred.values[VA]).sum())
            row['diff_test']=int((po[TE]!=frame.pred.values[TE]).sum())
        thr_rows.append(row)
    if not verify:
        frame['pred']=ans['po']
        frames[n]=frame
        truth[n]=ans['st']
        models[n]=pick
    cutpred[n]=ans['cvcut']

def logit(X0,y0,XX):
    clf=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                   LogisticRegression(C=.1,max_iter=500,random_state=42))
    clf.fit(X0,y0)
    return clf.predict_proba(XX)[:,1]
def regression(df,cols,perfold=False):
    arr=df[cols].to_numpy(dtype=float)
    g=df.fold.to_numpy(int)
    target=df.hit.to_numpy(int)
    p=np.zeros(len(df))
    mf=df.model_fold.to_numpy() if perfold else None
    for k in range(5):
        tr=(g>=0)&(g!=k)
        evalm=(g==k)|((mf==str(k)) if perfold else (g<0))
        res=logit(arr[tr],target[tr],arr[evalm])
        if not perfold:
            res/=np.where(g[evalm]<0,5.,1.)
        p[evalm]+=res
    w=df[['chat_id','raw']].copy()
    w['score']=p
    if perfold:
        w=w.groupby(df.cand,sort=False).agg({'chat_id':'first','raw':'first','score':'mean'})
    return w
def gettop(w):
    return w.sort_values('score',kind='stable',ascending=False).drop_duplicates('chat_id').set_index('chat_id').rename(columns={'raw':'top_raw'}).reindex(X.index)
def build_lr():
    global thr0,thr_rows,cutpred,lrpack
    thr_rows=[];cutpred={};lrpack={}
    thr0=report('thresholds.csv').set_index(['variant','mode'])
    for n in TAGS:replay(n,None,verify=True)
    t=save(thr_rows,'thresholds')
    assert (t.loc[t.chosen & t.model.ne('FINAL'),['diff_val','diff_test','diff_oof']]==0).all().all()
    print('Порог — расхождения с отчётом и прогнозами')
    print(t.query('chosen')[['model','mode','delta_oof','delta_cut','diff_oof','diff_val','diff_test']].to_string(index=False))
    replay('LR5',gettop(regression(a.cam,FIVE)))
    lr=frames['LR5']
    assert np.isclose(metrics(truth['LR5'],'oof')['macro'],.879929115)
    assert np.isclose(metrics(truth['LR5'],'val')['macro'],.909604184)
    if answer is not None:
        p=pd.read_csv(answer,dtype=str,keep_default_na=False).set_index('chat_id',verify_integrity=True).target_price
        assert set(p.index)==set(X.index[TE])
        assert np.array_equal(p.loc[X.index[TE]],lr.pred[TE])
        print('LR5 повторена по 3349 строкам второй отправки')
    assert (lr.pred[TE]!=N).sum()==1222
    if first_pred is not None:assert (lr.pred.values[TE]!=first_pred).sum()==83

def demos():
    c=a.cam
    replay('LR6base',gettop(regression(c[c.from_span==0].copy(),FIVE)))
    # G7 хранит по пять строк на кандидата в val и test. Каждый классификатор
    # использует выход нейросети того же фолда. После классификации усредняем.
    row=cat.drop_duplicates('cand').set_index('cand')
    avg=cat.groupby('cand',sort=False)[FIVE].mean()
    avg=row.drop(columns=FIVE).join(avg).reset_index()
    replay('LR7mean',gettop(regression(avg,FIVE)))
    extra4=['s_'+k for k in ENC[3:7]]
    chats=['c_CM','c_CL']
    seeds=['s_JL2','s_JM2','sp_Q2b_exact']
    big=['sp_QL_exact','sp_XQ_exact']
    grids={
      'LR7base':FIVE,
      'LR7enc':FIVE+extra4,
      'LR7chat':FIVE+extra4+chats,
      'LR7seed':FIVE+extra4+chats+seeds,
      'LR7all':FIVE+extra4+chats+seeds+big,
      'LR7qa':FIVE+['sp_Q2b_exact']+big,
    }
    for n,cols in grids.items():
        w=regression(cat,cols,True)
        replay(n,gettop(w))
        lrpack[n]=w
    # Возврат дополнительных форм из G6. Основной набор, пропуски и порядок строк контролируются.
    for n,tag in [('LR7base','LR7baseX'),('LR7all','LR7allX')]:
        cols=grids[n]
        ext=c[c.from_span==1].copy()
        ext['cand']=np.arange(len(ext))+int(cat.cand.max())+1
        for co in cols:
            if co not in ext:ext[co]=np.nan
        # Используем только две оценки G6 у новых форм. Ниже это выделено как отдельный опыт.
        et=[ext[ext.fold>=0].assign(model_fold='own')]+[ext[ext.fold<0].assign(model_fold=str(k)) for k in range(5)]
        take=['cand','chat_id','raw','fold','model_fold','hit']+cols
        exp=pd.concat([cat[take]]+[e[take] for e in et],ignore_index=True)
        w=regression(exp,cols,True)
        replay(tag,gettop(w))
        lrpack[tag]=w
    for target in ['E2','R2','R4','LR7allX']:
        for weight in [1,2]:
            # Вес LR5 равен weight, вес второй модели равен 1.
            h=a.vote_lr(frames['LR5'],frames[target],weight/(weight+1))
            replay(f'Mix{weight}_{target}',h)
    save(thr_rows,'thresholds')
    print('Проверки на CPU')
    print(pd.DataFrame(thr_rows).query('chosen')[['model','mode','oof','val','Goods','Transport','Realty','Services','prices_test']].round(5).to_string(index=False))

def final_checks():
    from sklearn.model_selection import StratifiedKFold
    rows=[]
    f=frames['FINAL']
    c=choice['variants'][run['submit']]['cuts']
    vf=fold.copy()
    for k,(_,i) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(y[VA],X[VA].vertical+'_'+X[VA].target.ne(N).astype(str))):
        vf[np.flatnonzero(VA)[i]]=k
    for name in ['train','train+val','cv42','saved']:
        mask=OO if name=='train' else ~TE
        h=modes(f[mask],y[mask],v[mask])['shrink'] if name!='saved' else c
        out=choose(f,v,h)
        if name!='saved':
            kf=vf if name=='cv42' else fold
            for k in range(5):
                m=mask&(kf!=k)
                b=modes(f[m],y[m],v[m])['shrink']
                out[kf==k]=choose(f[kf==k],v[kf==k],b)
        rows.append(dict(source=name,**h,**{'diff_'+s:(out[ix]!=f.pred.values[ix]).sum() for s,ix in idx.items()}))
    assert all(rows[2]['diff_'+s]==0 for s in S)
    print(save(rows,'final_thresholds').round(5).to_string(index=False))
    for k in ['R0','R1','R2','R3','R4','FINAL']:
        d=choice['variants'][desc(k)]
        print(k,d['recipe'],[co for co in d['cols'] if co.startswith('s_') and co.endswith('_p')])
    print('G7 E2 components')
    votes=['W','H_big','R2']
    sc=pd.concat([frames[n].score for n in votes],axis=1).to_numpy()
    raws=pd.concat([frames[n].top_raw for n in votes],axis=1).to_numpy()
    sums=np.where(raws[:,:,None]==raws[:,None,:],sc[:,None,:],0).sum(axis=2)
    pred=raws[np.arange(len(X)),sums.argmax(axis=1)]
    assert np.array_equal(pred,frames['E2'].top_raw)
    assert np.allclose(sums.max(axis=1)/3,frames['E2'].score,equal_nan=True)
    print((pred!=frames['E2'].top_raw).sum(),np.nanmax(abs(sums.max(axis=1)/3-frames['E2'].score)))
    rows=[]
    for n1,n2 in itertools.combinations(['W','H_big','R2','FINAL','E2','R4','LR5','G6_E2','H_small'],2):
        f1,f2=frames[n1],frames[n2]
        for s,ix in idx.items():
            m=ix&f1.score.notna().values&f2.score.notna().values
            rows.append(dict(model=n1,other=n2,split=s,both=m.sum(),rho=spearmanr(f1.score[m],f2.score[m]).statistic,
                             top_diff=(f1.top_raw.values[ix]!=f2.top_raw.values[ix]).sum(),pred_diff=(f1.pred.values[ix]!=f2.pred.values[ix]).sum()))
    save(rows,'correlations')
    save(tab,'variants')
    for src in ['single_models','patterns','learning_curve','importance_groups','importance','label_noise']:
        save(report(src+'.csv'),src)
def spans():
    original=(a.z6,a.ids)
    a.z6=z;a.ids=keys
    pools={}
    data=[]
    for model in QA:
        h=a.span_top(model)
        pools[model]=h
        data+=a.simple_test(model,h[h['rank']==0].set_index('chat_id'))
    save(data,'unconstrained_qa')
    a.z6,a.ids=original
    rows=[]
    base=set(zip(cat.chat_id,cat.raw))
    all6=set(zip(a.cam.chat_id,a.cam.raw))
    for s,df in a.parts.items():
        gold=set(zip(df.index,df.target)) if s!='test' else set()
        for n in (1,2):
            sets={}
            for model,pool in pools.items():
                sets[model]=set()
                for cid,k,mi,a0,b,r,sc in pool.itertuples(index=False,name=None):
                    if k>=n or cid not in df.index or sc < -3 or (cid,r) in base: continue
                    if r!=r.strip() or r.endswith('?') or '\n' in r or len(r)>40 or a.SERVICE.search(r): continue
                    if re.search(r'\d',r) or a.WORDS.search(r):sets[model].add((cid,r))
            sets['G7_all']=set().union(*sets.values())
            sets['G7_small']=sets['Q2']|sets['N3']|sets['Q2b']
            sets['G7_pair']=sets['Q2']|sets['N3']
            sets['large_only']= (sets['XQ']|sets['QL'])-sets['G7_small']
            sets['G6_actual']={i for i in all6-base if i[0] in df.index}
            sets['union']=sets['G7_all']|sets['G6_actual']
            for model,p in sets.items():
                for d in V+['ALL']:
                    take={i for i in p if d=='ALL' or df.at[i[0],'vertical']==d}
                    rows.append(dict(split=s,top=n,model=model,vertical=d,added=len(take),
                                     hits=len(take&gold) if s!='test' else np.nan,
                                     new_vs_g6=len(take-all6),extra_hits=len((take-all6)&gold) if s!='test' else np.nan))
    print(save(rows,'pools').query("vertical=='ALL' and top==1").to_string(index=False))

def make_model(name,choose_new,old='LR5',new='E2'):
    f=frames[old].copy()
    f.loc[choose_new]=frames[new].loc[choose_new]
    frames[name]=f
    truth[name]=mark(f.pred.values)

def routing():
    base=set(zip(cat.chat_id,cat.raw))
    pick=frames['LR5'].pred
    outside=np.array([(c,p) not in base and p!=N for c,p in pick.items()])
    make_model('E2_keepX',outside,'E2','LR5')
    make_model('R4_keepX',outside,'R4','LR5')
    make_model('Transport',v=='Transport')
    make_model('NoServices',v!='Services')
    make_model('TransportX',v=='Transport',new='E2_keepX')
    rows=[]
    for margin in [0,.003,.005]:
        go=np.zeros(len(v),bool)
        for k in [0,1,2,3,4,-1]:
            m=OO&(fold!=k)
            out=fold==k if k>=0 else ~OO
            gap=metric(truth['E2'][m],v[m])-metric(truth['LR5'][m],v[m])
            go[out]=np.isin(v[out],np.array(V)[gap>margin])
            rows.append(dict(margin=margin,excluded=k,**dict(zip(V,gap)),picks=' '.join(np.array(V)[gap>margin])))
        make_model('OOFroute'+str(margin),go)
    save(rows,'routes')

def summarize(B=30000):
    b='LR5'
    raw=[];ms=[];fl=[];test=[];tests=[];pair=[]
    for n,st in truth.items():
        for s in ['oof','val']:
            ms.append(dict(model=n,split=s,**metrics(st,s),**counts(st,s)))
            for d in V:
                m=idx[s]&(v==d)
                raw.append(dict(model=n,split=s,vertical=d,**detail(st[m])))
        for k in range(5):
            m=(fold==k)
            f=metric(st[m],v[m])
            fl.append(dict(model=n,fold=k,macro=f.mean(),**dict(zip(V,f)),delta_lr=f.mean()-metric(truth[b][m],v[m]).mean()))
    save(raw,'verticals')
    save(ms,'metrics')
    save(fl,'folds')
    for s,ix in idx.items():
        for n in frames:
            if n==b:continue
            for d in V+['macro']:
                m=ix if d=='macro' else ix&(v==d)
                prev=frames[b].pred.to_numpy()[m]
                p=frames[n].pred.to_numpy()[m]
                r=dict(split=s,model=n,vertical=d,n=m.sum(),prices=(p!=N).sum(),diff=(prev!=p).sum(),
                       added=((prev==N)&(p!=N)).sum(),dropped=((prev!=N)&(p==N)).sum(),
                       altered=((prev!=N)&(p!=N)&(prev!=p)).sum())
                if (first_pred is not None) and s=='test':
                    r['diff_first']=(p!=first_pred[m[TE]]).sum()
                if s!='test':
                    yy=y[m]
                    r['gain']=((p==yy)&(p!=prev)).sum()
                    r['loss']=((prev==yy)&(p!=prev)).sum()
                    r['neither']=((prev!=yy)&(p!=yy)&(p!=prev)).sum()
                test.append(r)
    save(test,'changes')
    pairs=[(b,n) for n in truth if n!=b]+[
        ('G6_E2','E2'),('B5','E2'),('B5','LR5'),('V1','R0'),('R0','R1'),('R1','R2'),
        ('R2','R3'),('R3','R4'),('R2','W'),('R2','S'),('R2','E2'),('W','E1'),('E2','FINAL'),
        ('LR6base','LR5'),('LR7base','LR7baseX'),('LR7all','LR7allX'),('LR7base','LR7all'),
        ('E2','E2_keepX'),('R4','R4_keepX'),('E2','R4'),('LR7baseX','LR7allX')]
    for x1,x2 in pairs:
        for s in ['oof','val']:
            m=idx[s]
            for r in paired(truth[x1][m],truth[x2][m],v[m],n=B):
                pair.append(dict(ref=x1,model=x2,split=s,boot=B,**r))
    save(pair,'paired')
    print('Сводные таблицы готовы')

def digits(t):
    return re.sub(r'\D','',str(t))

def diagnostics():
    rows=[];ceil=[];cover=[];conf=[];sw=[];oracles=[]
    base=cat.drop_duplicates('cand')
    by={p:set(zip(q.chat_id,q.raw)) for p,q in [('v3',base),('v3plus',a.cam)]}
    covered={q:np.array([(cid,t) in c for cid,t in zip(X.index,y)]) for q,c in by.items()}
    for n in ['LR5','E2','FINAL','R4','G6_E2','LR7baseX','E2_keepX','LR7allX','TRX']:
        f=frames[n]
        top=f.top_raw.to_numpy()
        st=truth[n]
        yy=y!=N
        exists=covered['v3' if n in TAGS else 'v3plus']
        exact=top==y
        assert np.all(exists[exact&~TE])
        pool=base if n in TAGS else a.cam
        multi=X.index.map(pool.groupby('chat_id').raw.nunique()).fillna(0).to_numpy()
        cats={'extra':st==1,'no_gold':yy&~exists,'bad_top_none':yy&exists&~exact&(st==2),
              'bad_top_price':yy&exists&~exact&(st==3),'miss_gold_top':yy&exact&(st==2)}
        dd=np.array([digits(a1)==digits(b1) and digits(a1)!='' for a1,b1 in zip(y,top)])
        assert np.array_equal(sum(cats.values())[~TE],np.isin(st,[1,2,3])[~TE].astype(int))
        for s in ['oof','val']:
            m=idx[s]
            for d in V+['ALL']:
                take=m&(v==d) if d!='ALL' else m
                rows.append(dict(model=n,split=s,vertical=d,**{k:(take&vals).sum() for k,vals in cats.items()},
                    same_digits=(take&dd&cats['bad_top_price']).sum(),errors=np.isin(st[take],[1,2,3]).sum(),
                    gold=(take&yy).sum(),covered=(take&exists).sum(),top_hit=(take&exact).sum(),
                    no_pool=(take&(multi==0)).sum(),no_pool_gold=(take&(multi==0)&yy).sum(),
                    pos_no_exact_but_pred=(take&cats['no_gold']&(st==3)).sum()))
            for name,mask in [('zero',multi==0),('one',multi==1),('multiple',multi>1)]:
                take=m&mask
                cover.append(dict(split=s,model=n,group=name,**detail(st[take])))
            for k,scenario in {
                   'observed':st,
                   'perfect_gate':np.where(~yy,0,np.where(exact,4,2)),
                   'perfect_pool_choice_gate':np.where(~yy,0,np.where(exists,4,2)),
                   'fix_uncovered_only':np.where(cats['no_gold'],4,st),
                   'fix_wrong_top_only':np.where(cats['bad_top_price']|cats['bad_top_none'],4,st),
                   'fix_false_accept_only':np.where(cats['extra'],0,st),
                   'fix_true_reject_only':np.where(cats['miss_gold_top'],4,st),
                   'fix_services_only':np.where(v=='Services',np.where(yy,4,0),st)}.items():
                ceil.append(dict(model=n,split=s,scenario=k,**metrics(scenario,s)))
        score=f.score.to_numpy()
        for s,m in idx.items():
            for d in V+['ALL']:
                take=m&(v==d) if d!='ALL' else m
                for l,h in [(0,.1),(.1,.25),(.25,.5),(.5,.75),(.75,.9),(.9,.99),(.99,1.001)]:
                    k=take&(score>=l)&(score<h)
                    if not k.any():continue
                    conf.append(dict(model=n,split=s,vertical=d,lo=l,hi=h,n=k.sum(),avg_score=score[k].mean(),
                             gold_top=exact[k].mean() if s!='test' else np.nan,
                             errors=np.isin(st[k],[1,2,3]).sum() if s!='test' else np.nan))
    for nn in [['LR5','E2'],['LR5','G6_E2','E2','R4'],['LR5']+TAGS[1:-1]]:
        stack=np.stack([truth[n] for n in nn],axis=1)
        for s in ['oof','val']:
            orc=np.where((stack==4).any(axis=1),4,np.where((stack==0).any(axis=1),0,np.where((stack==2).any(axis=1),2,stack[:,0])))
            oracles.append(dict(pool='+'.join(nn),split=s,**metrics(orc,s),**counts(orc,s)))
    e=truth['E2'];l=truth['LR5']
    for s in ['oof','val']:
        for d in V+['ALL']:
            m=idx[s]&(v==d) if d!='ALL' else idx[s]
            for z,k in enumerate(['lr_both_none','lr_extra','lr_miss','lr_wrong','lr_exact']):
                sw.append(dict(split=s,vertical=d,state=k,**dict(zip(['none','extra','miss','wrong','exact'],np.bincount(e[m&(l==z)],minlength=5)))))
    save(sw,'transition_lr5_e2')
    save(oracles,'oracle_finished')
    save(ceil,'ceilings')
    save(rows,'errors')
    save(cover,'multiplicity')
    save(conf,'scores')

def influence(st):
    hit=2*(st==4).astype(float)
    den=(st>0).astype(float)+np.isin(st,[3,4]).astype(float)
    return (hit-hit.sum()/den.sum()*den)/den.mean()

def robust_routes():
    from scipy.stats import norm
    rows=[]
    for crit,name in [(1.959964,'Route95'),(norm.ppf(1-.05/8),'Route4')]:
        take=np.zeros(len(v),bool)
        for k in [0,1,2,3,4,-1]:
            for d in V:
                m=OO&(fold!=k)&(v==d)
                p=truth['LR5'][m];q=truth['E2_keepX'][m]
                gap=detail(q)['f1']-detail(p)['f1']
                std=np.std(influence(q)-influence(p),ddof=1)/np.sqrt(m.sum())
                pick=gap>crit*std
                if pick:
                    take|=((fold==k) if k>=0 else ~OO)&(v==d)
                rows.append(dict(rule=name,excluded=k,vertical=d,delta=gap,se=std,z=crit,lower=gap-crit*std,use_e2x=pick))
        make_model(name,take,new='E2_keepX')
    make_model('TRX',np.isin(v,['Transport','Realty']),new='E2_keepX')
    print(save(rows,'routing_tests').query('use_e2x').groupby(['rule','excluded']).vertical.agg(' '.join))
    assert np.array_equal(frames['Route4'].pred[~OO],frames['TRX'].pred[~OO])
    stats=[];ds=[];by=[]
    for s,ix in idx.items():
        for d in V:
            m=ix&(v==d)
            p=frames['LR5'].pred.to_numpy()
            r=frames['TRX'].pred.to_numpy()
            for name,test in [('added',(p==N)&(r!=N)),('dropped',(p!=N)&(r==N)),('edit',(p!=N)&(r!=N)&(r!=p)),('any',r!=p)]:
                t=m&test
                stats.append(dict(split=s,vertical=d,action=name,n=t.sum(),old_C=0 if s=='test' else (truth['LR5'][t]==4).sum(),new_C=0 if s=='test' else (truth['TRX'][t]==4).sum(),
                                  delta_P=(r[t]!=N).sum()-(p[t]!=N).sum()))
            ds.append(dict(split=s,vertical=d,n=m.sum(),positive=(y[m]!=N).sum() if s!='test' else np.nan,
                        positive_share=(y[m]!=N).mean() if s!='test' else np.nan,
                        no_v3=frames['E2'].top_raw[m].eq('').sum(),lr5=(p[m]!=N).sum(),trx=(r[m]!=N).sum(),
                        e2=frames['E2'].pred[m].ne(N).sum(),final=frames['FINAL'].pred[m].ne(N).sum()))
    st=pd.DataFrame(stats);st.loc[st.split=='test',['old_C','new_C']]=np.nan
    save(st,'trx_changes')
    save(ds,'dataset')
    # Пределы изменения F1 при известном P и округлённом F1 второй отправки.
    for d,score in [('Transport',.939),('Realty',.917)]:
        m=TE&(v==d);p=frames['LR5'].pred.to_numpy()[m];q=frames['TRX'].pred.to_numpy()[m]
        old=int((p!=N).sum());new=int((q!=N).sum())
        low=-int(((p!=N)&(p!=q)).sum());high=int(((q!=N)&(p!=q)).sum())
        feasible=[]
        for t in range(m.sum()+1):
            c=round((old+t)*score/2.)
            base=2*c/(old+t)
            if c>min(t,old) or abs(base-score)>.00050000001:continue
            for delta in range(low,high+1):
                if not 0<=c+delta<=min(new,t): continue
                feasible.append((delta,2*(c+delta)/(new+t)-base))
        df=pd.DataFrame(feasible,columns=['delta_c','delta_f1'])
        for delta,g in df.groupby('delta_c'):
            by.append(dict(vertical=d,old_p=old,p=new,delta_c=delta,delta_macro_min=g.delta_f1.min()/4,
                      delta_macro_max=g.delta_f1.max()/4))
    save(by,'test_bounds')
    # Свойства ошибок на общих срезах. Эвристики на тексте не определяют разметку.
    slices=[];sensitivity=[]
    buy=r'\b(?:выкуп\w*|скуп\w*|прода[юм]\w*|продать|сдать|забер[её]те|купите|покупаете|забираете|хочу за|предлагаю на выкуп)\b'
    sell=r'\b(?:выкуп\w*|скуп\w*|готовы отдать|хотите за|готовы продать|за скольк\w* прода\w*|за скольк\w* отда\w*|купим|покупаем|выкупим|пришлите фото|фото авто)\b'
    pr=X.msg.map(lambda msgs:any(bool(re.search(sell if x['side'] else buy,x['text'],flags=re.I)) for x in msgs)).values
    cars=X.msg.map(lambda ms:any(re.search(r'\b(?:машин\w*|авто\w*|пробег\w*|пежо|опель|форд|ваз|лада|дтп|кузов\w*|птс)\b',x['text'],re.I) for x in ms)).values
    multi=(X.index.map(cat.groupby('chat_id').raw.nunique()).fillna(0).to_numpy()>1)
    for s,ix in idx.items():
        for name,mask in [('buyout',pr),('cars',cars),('car_or_buyout',pr|cars),('other',~(pr|cars)),('all',np.ones(len(X),bool))]:
            m=ix&(v=='Services')&mask
            for k in ['LR5','E2','R4','G6_E2','S']:
                st=truth[k];good=frames[k].pred.to_numpy()
                row=dict(split=s,model=k,subset=name,n=m.sum(),returned=(good[m]!=N).sum(),different=(good[m]!=frames['LR5'].pred.values[m]).sum())
                if s!='test': row.update(detail(st[m]))
                slices.append(row)
        for k in ['E2','LR5','TRX']:
            for d in V+['ALL']:
                mm=ix if d=='ALL' else (ix&(v==d))
                f=frames[k];q=f.score.to_numpy()
                for label,b in [('two_or_more',multi),('mid',(q>=.25)&(q<.75)),('very_high',q>=.9),
                                ('disagree',frames['LR5'].pred.values!=frames['E2'].pred.values),
                                ('either', (frames['LR5'].pred.values!=frames['E2'].pred.values)|((q>=.25)&(q<.75)))]:
                    m=mm&b
                    if s=='test':r={}
                    else:
                        st=truth[k]; err=np.isin(st,[1,2,3])
                        p=st.copy()
                        p[m]=np.where(y[m]==N,0,4)
                        r=dict(errors=(err&m).sum(),share_errors=(err&m).sum()/max(1,(err&mm).sum()),
                            oracle=metrics(p,s)['macro'])
                    sensitivity.append(dict(model=k,split=s,vertical=d,rule=label,n=m.sum(),fraction=m.sum()/mm.sum(),**r))
    save(slices,'service_slices')
    save(sensitivity,'routing_oracle')

def export_csv(path):
    out=Path(path);out.parent.mkdir(parents=True,exist_ok=True)
    t=frames['TRX'].loc[TE,['pred']].rename(columns={'pred':'target_price'})
    t.to_csv(out,encoding='utf-8',lineterminator='\n',quoting=csv.QUOTE_MINIMAL)
    again=pd.read_csv(out,dtype=str,keep_default_na=False).set_index('chat_id',verify_integrity=True)
    assert again.equals(t) and t.shape==(3349,1) and t.index.equals(a.parts['test'].index)
    assert all(p==N or (p and p.strip()==p and not p.endswith('?') and any(p in m['text'] and not m['side'] for m in ms)) for p,ms in zip(t.target_price,X.msg[TE]))
    assert t.target_price.ne(N).sum()==1220
    digest=file_sha(out.read_bytes())
    print('Проверено',out,digest)
    if digest!='a323242d6beaca4fcd947021ef8c08b806f9532abe6a823017b4f48b15c25db8':
        raise ValueError('Хеш ответа отличается от проверенного. Сверьте версии данных и библиотек.')

def next_step():
    st=truth['TRX']
    scores=frames['TRX'].score.values
    take=(frames['LR5'].pred.values!=frames['E2'].pred.values)|((scores>=.25)&(scores<.75))
    m6=X.index.isin(a.cam[a.cam.hit].chat_id)
    has=X.index.isin(a.cam.chat_id)
    two=(X.index.map(a.cam.groupby('chat_id').raw.nunique()).fillna(0).to_numpy()>1)
    # Две верхние строки и возможность NONE. Метки используются только для теоретических пределов.
    top2=(frames['LR5'].top_raw.values==y)|(frames['E2'].top_raw.values==y)
    menu=np.where(y==N,0,np.where(m6,4,2))
    ans=[]
    for s in ['oof','val']:
        for name,c in [('all',np.ones(len(X),bool)),('uncertain',take),('disagreement',frames['LR5'].pred.values!=frames['E2'].pred.values)]:
            for tag,oracle in [('v3plus',menu),('top_two',np.where(y==N,0,np.where(top2,4,2))),('free',np.where(y==N,0,4))]:
                pick=idx[s]&c
                ans.append(dict(split=s,rule=name,pool=tag,n=pick.sum(),existing_errors=(pick&np.isin(st,[1,2,3])).sum(),
                   **metrics(np.where(pick,oracle,st),s)))
    save(ans,'oracle_review')
    # Сценарий. Доля исправленных ошибок одинаковая для всех категорий. При порче верного ответа
    # судья возвращает другую цену, если это возможно, либо NONE для одиночной цены.
    fail=np.where(y==N,np.where(has,1,0),np.where(two,3,2))
    rows=[]
    for s in ['oof','val']:
        mm=idx[s]
        for cost in [0,.01,.025,.05,.1,.15,.2]:
            lines=[]
            for d in V:
                m=mm&(v==d);ok=np.isin(st,[0,4])
                err=m&take&~ok&np.isin(menu,[0,4])
                br=m&take&ok
                bc=lambda t,b:np.bincount(t[b],minlength=5).astype(float)
                base=bc(st,m)+cost*(bc(fail,br)-bc(st,br))
                gain=bc(menu,err)-bc(st,err)
                lines.append((base,gain))
            def proxy(q):
                return np.mean([a.f1_count(x+q*t) for x,t in lines])
            vals=np.arange(1001)/1000
            pp=np.mean([a.f1_count(x[None,:]+vals[:,None]*t[None,:]) for x,t in lines],axis=0)
            rows.append(dict(split=s,break_share=cost,**{'fix_'+str(i):proxy(i/100) for i in [0,25,50,75,90,100]},
                         required_for_94=vals[pp>=.94].min() if (pp>=.94).any() else np.nan))
    save(rows,'judge_scenarios')
    # Описательный анализ переноса состава 29 замен на test. F1 с двумя близкими P и T.
    # Интервалы в этом файле исключительно сценарные и зависят от сохранения распределения.

    res=[]
    for src in ['oof','val','both']:
        rng=np.random.default_rng(42)
        delta=np.zeros(60000)
        for d,score in [('Transport',.939),('Realty',.917)]:
            m=(v==d)
            p=frames['LR5'].pred.values;q=frames['TRX'].pred.values
            diff=np.zeros(len(delta))
            for rule in [(p==N)&(q!=N),(q==N)&(p!=N),(p!=N)&(q!=N)&(p!=q)]:
                ref=m&rule&(~TE if src=='both' else idx[src])
                a1=(m&rule&TE).sum()
                b1=(truth['TRX'][ref]==4).astype(int)-(truth['LR5'][ref]==4).astype(int)

                if (rule&(p==N)).any():support=np.array([0,1])
                elif (rule&(q==N)).any():support=np.array([-1,0])
                else:support=np.array([-1,0,1])
                prob=rng.dirichlet([(b1==x).sum()+.5 for x in support],len(delta))
                diff+=rng.multinomial(a1,prob)@support
            P=(p[TE&m]!=N).sum()
            change=(q[TE&m]!=N).sum()-P
            delta+=(2*diff-score*change)/(2*P+change)/4
        res.append(dict(source=src,assumption='T=P_LR5',mean_delta=delta.mean(),q05=np.quantile(delta,.05),
                    median=np.quantile(delta,.5),q95=np.quantile(delta,.95),share_positive=(delta>0).mean()))
    save(res,'transfer_scenarios')
    # Проверка точного наличия целевой строки в сообщениях всех покупателей.
    dist=[]
    for s in ['oof','val']:
        for d in V:
            m=idx[s]&(v==d)&(y!=N)
            t=X[m]
            absent=t.apply(lambda r:not any((not msg['side']) and r.target in msg['text'] for msg in r.msg),axis=1)
            dist.append(dict(split=s,vertical=d,prices=m.sum(),absent_in_buyer=absent.sum()))
    save(dist,'verbatim')

def review_queue(path):
    # Никаких текстов и целевых ответов. Размеченные чаты для анализа присоединяются локально.
    f = frames['TRX']
    disagree = frames['LR5'].pred != frames['E2'].pred
    mid = f.score.ge(.25) & f.score.lt(.75)
    d = X.loc[disagree | mid, ['split', 'vertical', 'fold']].copy()
    d['disagree'] = disagree.loc[d.index]
    d['mid_score'] = mid.loc[d.index]
    assert d['split'].value_counts().to_dict() == {'oof':1150, 'val':159, 'test':184}
    path.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(path, encoding='utf-8')
    print('Выборка для следующего опыта', path, len(d))

def main():
    parser=argparse.ArgumentParser(description='Аудит моделей G7 и проверка гибрида LR5 с E2')
    for key in ['data','g4','g6','g7']:
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--first',type=Path)
    parser.add_argument('--lr5',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--export',type=Path,help='Сохранить отдельно проверенный ответ TRX')
    parser.add_argument('--boot',type=int,default=30000)
    parser.add_argument('--review',type=Path,help='Локальный CSV идентификаторов для проверки спорных диалогов')
    args=parser.parse_args()
    outputs = [p.resolve() for p in (args.export, args.review) if p]
    inputs = [p.resolve() for p in (args.first, args.lr5, args.g4, args.g6, args.g7, args.data) if p]
    if set(inputs).intersection(outputs) or len(set(outputs)) != len(outputs):
        parser.error('Для файлов результатов нужны разные пути, отличные от входных данных')
    start(args.data,args.g4,args.g6,args.g7,args.out,args.first,args.lr5)
    build_lr()
    final_checks()
    demos()
    routing()
    robust_routes()
    diagnostics()
    next_step()
    spans()
    summarize(args.boot)
    if args.export:export_csv(args.export)
    if args.review:review_queue(args.review)
if __name__=='__main__':main()
