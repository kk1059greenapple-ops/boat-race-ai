"""フェーズ3：割安な目（AIの確率÷人気の確率が高い目）を使った狙い目度の候補の検証。
先に scripts/phase3_evaluate.py と同じ前処理で作った C.parquet（補正後の確率＋オッズ）を読む。
"""
import sys, numpy as np, pandas as pd, pickle
sys.path.insert(0,'/Users/katokazuya/Documents/boat-race-ai')
from boatrace_ai.dataset import KEY, load_odds
cal=pickle.load(open('models/phase3_calibration.pkl','rb'))
C=pd.read_parquet('data/features/pred_combos.parquet')
X=pd.read_parquet('data/features/boats_features.parquet'); X=X[X.race_date>='2026-01-01']
act=X[X.place<=3].pivot_table(index=KEY,columns='place',values='boat',aggfunc='first').dropna(); act.columns=['a1','a2','a3']; act=act.astype(int).reset_index()
C=C.merge(act,on=KEY); C['hit']=((C.b1==C.a1)&(C.b2==C.a2)&(C.b3==C.a3)).astype(int)
C['combo']=C.b1.astype(str)+'-'+C.b2.astype(str)+'-'+C.b3.astype(str)
C['rid']=C.groupby(KEY).ngroup()
p=C.prob**cal['power_a']; C['p']=p/p.groupby(C.rid).transform('sum')
O=load_odds(); C=C.merge(O[KEY+['combo','odds']],on=KEY+['combo'],how='left')
C['period']=np.where(C.race_date>='2026-06-07','test','calib')
R=X.drop_duplicates(KEY)[KEY+['trifecta_payout','payouts_json']]
C=C.merge(R[KEY+['trifecta_payout']],on=KEY)
C.to_parquet('data/features/C_eval.parquet',index=False)
print(C.shape)
C=pd.read_parquet('data/features/C_eval.parquet')
ok=C.groupby('rid').odds.transform(lambda s:s.notna().mean()>0.9); C=C[ok&C.odds.notna()&(C.odds>0)].copy()
C['m']=(1/C.odds)/(1/C.odds).groupby(C.rid).transform('sum'); C['r']=C.p/C.m
C=C.sort_values(['rid','p'],ascending=[True,False]); C['rk']=C.groupby('rid').cumcount()+1
C['ev']=C.p*C.odds
nr=C.rid.nunique()
print('overall flat ROI of value combos (AI top N & r>=tau), per period')
for N in [10,20,30,40]:
    for tau in [1.0,1.2,1.5]:
        s=C[(C.rk<=N)&(C.r>=tau)]
        out=[]
        for per in ['calib','test']:
            x=s[s.period==per]; out.append(f"{per}: n/race={len(x)/C[C.period==per].rid.nunique():.2f} ROI={(x.hit*x.odds).sum()/len(x):.3f}")
        print(f' N={N} tau={tau}',' | '.join(out))
# race-level score: S = sum over value combos (top20,r>=1.2) of p*(odds) - count  ... test quintiles on value-set ROI and AI10 ROI
for N,tau in [(20,1.2),(30,1.2),(20,1.0)]:
    s=C[(C.rk<=N)&(C.r>=tau)].copy()
    g=s.groupby('rid').agg(n=('p','size'),psum=('p','sum'),evm=('ev','mean'),ret=('hit',lambda h: (h*s.loc[h.index,'odds']).sum()))
    g['period']=C.groupby('rid').period.first().reindex(g.index)
    g['bet']=g.n
    # candidates: psum (prob that a value combo hits), evm (mean EV), psum*evm
    allr=C.groupby('rid').period.first().to_frame()
    for sc in ['psum','evm']:
        res=[]
        for per in ['calib','test']:
            d=g[g.period==per].copy()
            d['q']=pd.qcut(d[sc].rank(method='first'),5,labels=False)
            res.append(per+' '+' '.join(f"{x.ret.sum()/x.bet.sum():.3f}" for _,x in d.groupby('q')))
        print(f'N={N} tau={tau} score={sc} races_with_value={len(g)}/{nr}:', ' | '.join(res))
