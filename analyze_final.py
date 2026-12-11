import csv, statistics as st, collections
def rd(f): return list(csv.DictReader(open(f)))
def med(rows, **kw):
    s=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
    assert len(s)==1,(kw,len(s)); return float(s[0]['median_s'])
rep=[rd(f'repeat_{i}.csv') for i in (1,2,3)]
abl=rd('ablation.csv'); v2=rd('ablation_v2.csv'); ty=rd('types_final.csv'); big=rd('big_5e8.csv')
ct=rd('cutoffs_task.csv'); cm=rd('cutoffs_merge.csv')
P=[1,2,4,8,16,32,64]
print("== thread sweep n=1e8 (median of 3 repeat medians; [min..max])")
std=[med(r,algo='std_sort',type='uniform') for r in rep]; print("std_sort",st.median(std),std)
sp={}
for a in ('psort','gnu_parallel'):
    t1=st.median([med(r,algo=a,threads=1) for r in rep]); 
    for p in P:
        ts=[med(r,algo=a,threads=p) for r in rep]; m=st.median(ts)
        sp[(a,p)]=(m,t1/m,t1/m/p,min(ts),max(ts))
        print(f"{a:13s} p={p:2d} T={m:.4f} S={t1/m:6.2f} eff={t1/m/p:.2f} range[{min(ts):.4f},{max(ts):.4f}] vs_std={st.median(std)/m:.2f}")
print("psort/gnu time ratio:",{p:round(sp[('psort',p)][0]/sp[('gnu_parallel',p)][0],2) for p in P})
print("p=4 psort per-repeat:",[med(r,algo='psort',threads=4) for r in rep], "max single runs:",[max(float(x) for x in [rr for rr in r if rr['algo']=='psort' and rr['threads']=='4'][0]['runs_s'].split(';')) for r in rep])
print("p=8 per-repeat:",[med(r,algo='psort',threads=8) for r in rep])
print("== ablation 1e8")
for a in ('psort_v1','psort','psort_v4','gnu_parallel'):
    print(a,[med(abl,algo=a,threads=p) for p in (1,8,64)])
print('V2',[med(v2,algo='psort',threads=p) for p in (1,8,64)])
print("== 5e8", {(a,p):med(big,algo=a,threads=p) for a in ('psort','gnu_parallel') for p in (1,8,64)}, med(big,algo='std_sort'))
print("== types 1e7")
for t in ('uniform','sorted','reverse','almost','dups'):
    r=[x for x in ty if x['type']==t]; s=med(r,algo='std_sort')
    row=[t,f"{s:.3f}"]
    for a in ('psort','psort_v4','gnu_parallel'):
        t1,t8,t64=(med(r,algo=a,threads=p) for p in (1,8,64)); row+= [f"{t1/s:.2f}",f"{t1/t8:.1f}",f"{t1/t64:.1f}"]
    print(row, " 64thr psort/gnu time:", round(med(r,algo='psort',threads=64)/med(r,algo='gnu_parallel',threads=64),2),
          " 8thr:", round(med(r,algo='psort',threads=8)/med(r,algo='gnu_parallel',threads=8),2))

print("== IPS4o (node cn6; psort/gnu re-run in the same process)")
isw=rd('ips4o_sweep.csv'); ity=rd('ips4o_types.csv'); ibg=rd('ips4o_5e8.csv')
i1=med(isw,algo='ips4o',threads=1)
for p in P:
    i=med(isw,algo='ips4o',threads=p); ps=med(isw,algo='psort',threads=p); gn=med(isw,algo='gnu_parallel',threads=p)
    print(f"p={p:2d} ips4o T={i:.4f} S={i1/i:.1f} eff={i1/i/p:.2f} psort/ips4o={ps/i:.2f} gnu/ips4o={gn/i:.2f} vs_std={med(isw,algo='std_sort',threads=1)/i:.1f}")
for t in ('uniform','sorted','reverse','almost','dups'):
    r=[x for x in ity if x['type']==t]
    print(t,{a:[round(med(r,algo=a,threads=p)*1000,3) for p in (1,8,64)] for a in ('ips4o','psort','gnu_parallel')},"ms; std",round(med(r,algo='std_sort')*1000,1))
print("5e8",{(a,p):med(ibg,algo=a,threads=p) for a in ('ips4o','psort','gnu_parallel') for p in (1,8,64)})
