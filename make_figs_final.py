import csv, math, statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
def plain(ax,ticks):
    ax.yaxis.set_major_locator(FixedLocator(ticks)); ax.yaxis.set_major_formatter(FixedFormatter([('%g'%t) for t in ticks])); ax.yaxis.set_minor_locator(NullLocator())
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
  'font.size':8,'axes.labelsize':8,'legend.fontsize':6.5,'xtick.labelsize':7,'ytick.labelsize':7,
  'axes.linewidth':0.6,'lines.linewidth':1.2,'lines.markersize':3.5})
rd=lambda f: list(csv.DictReader(open(f)))
def get(rows,**kw):
    s=[r for r in rows if all(r[k]==str(v) for k,v in kw.items())]; assert len(s)==1,kw; return s[0]
med=lambda r: float(r['median_s'])
BL,OR,GR,GN,PU='#0072B2','#D55E00','#555555','#009E73','#CC79A7'
TH=[1,2,4,8,16,32,64]
rep=[rd(f'repeat_{i}.csv') for i in (1,2,3)]; big=rd('big_5e8.csv'); abl=rd('ablation.csv'); v2=rd('ablation_v2.csv')
isw=rd('ips4o_sweep.csv'); ibg=rd('ips4o_5e8.csv')
ct=rd('cutoffs_task.csv'); cm=rd('cutoffs_merge.csv')
# cutoffs_merge.csv in the zip was copied mid-run (2 of 11 rows). Rows below are from the pasted terminal log
# (median,min,max). REPLACE with the real CSV once uploaded: delete this block if len(cm)>=12.
if len(cm) < 11:
    LOG={(8,16384):(1.6482,1.4998,1.6556),(8,131072):(1.6243,1.5853,1.7508),(8,1048576):(1.6769,1.4885,1.8811),(8,8388608):(1.8863,1.7767,2.1456),(8,134217728):(2.8448,2.6764,3.2058),
         (64,16384):(0.3989,0.3903,0.4141),(64,131072):(0.3396,0.3293,0.3435),(64,1048576):(0.3962,0.3654,0.4065),(64,8388608):(0.7839,0.7170,0.8058),(64,134217728):(1.9059,1.8713,1.9136)}
    cm=[{'threads':str(p),'merge_cutoff':str(m),'task_cutoff':'32768','median_s':str(v[0]),'min_s':str(v[1]),'max_s':str(v[2])} for (p,m),v in LOG.items()]

# ---- Fig 1: scaling, n=1e8 (median of 3 independent runs; each repeat shown as a faint dot), 5e8 at 1/8/64
fig,(a,b)=plt.subplots(1,2,figsize=(7.16,2.45))
std=st.median([med(get(r,algo='std_sort')) for r in rep])
cols={'psort':(BL,'o','psort (ours)'),'gnu_parallel':(OR,'s','gnu_parallel')}
S={}
for alg,(c,mk,lab) in cols.items():
    allv=[[med(get(r,algo=alg,threads=p)) for p in TH] for r in rep]
    m=[st.median(x) for x in zip(*allv)]; S[alg]=m
    for v in allv: a.plot(TH,v,mk,color=c,alpha=0.35,markersize=2.5,ls='none')
    a.plot(TH,m,mk+'-',color=c,label=lab)
a.axhline(std,color=GR,ls='--',lw=0.9,label='std::sort (1 thread)')
a.set_xscale('log',base=2); a.set_yscale('log'); plain(a,[0.05,0.1,0.2,0.5,1,2,5,10]); a.set_xticks(TH); a.set_xticklabels([str(t) for t in TH])
a.set_xlabel('threads'); a.set_ylabel('sort time (s)'); a.set_title('(a) Time vs. threads, $n=10^8$ uniform',fontsize=8)
a.grid(True,which='major',lw=0.3,alpha=0.6); a.legend(loc='lower left',frameon=False)
for alg,(c,mk,lab) in cols.items():
    b.plot(TH,[S[alg][0]/t for t in S[alg]],mk+'-',color=c,label=lab+', $10^8$')
    t5=[med(get(big,algo=alg,threads=p)) for p in (1,8,64)]
    b.plot([1,8,64],[t5[0]/t for t in t5],mk,ls='--',color=c,alpha=0.65,label=lab+', $5{\\times}10^8$')
# IPS4o: one sweep on cn6 (psort and gnu were re-run there in the same process)
it=[med(get(isw,algo='ips4o',threads=p)) for p in TH]; S['ips4o']=it
a.plot(TH,it,'^-',color=GN,label='IPS4o')
b.plot(TH,[it[0]/t for t in it],'^-',color=GN,label='IPS4o, $10^8$')
t5=[med(get(ibg,algo='ips4o',threads=p)) for p in (1,8,64)]
b.plot([1,8,64],[t5[0]/t for t in t5],'^',ls='--',color=GN,alpha=0.65,label='IPS4o, $5{\\times}10^8$')
b.plot(TH,TH,':',color='black',lw=0.9,label='ideal')
b.set_xscale('log',base=2); b.set_yscale('log',base=2); b.set_xticks(TH); b.set_xticklabels([str(t) for t in TH]); b.set_yticks(TH); b.set_yticklabels([str(t) for t in TH])
b.set_xlabel('threads'); b.set_ylabel('speedup (own 1-thread time / time)'); b.set_title('(b) Speedup vs. threads',fontsize=8)
b.grid(True,which='major',lw=0.3,alpha=0.6); b.legend(loc='upper left',frameon=False,fontsize=5.8,labelspacing=0.25)
fig.tight_layout(pad=0.4,w_pad=1.2); fig.savefig('fig_scaling.pdf'); fig.savefig('fig_scaling.png',dpi=130); plt.close(fig)

# ---- Fig 2: (a) task cutoff (b) merge cutoff (c) ablation
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.16,2.3),gridspec_kw={'width_ratios':[1,1,0.9]})
tcs=[256,1024,4096,32768,262144,1048576,4194304]; ex=[int(math.log2(t)) for t in tcs]
def err(ax,xs,rows,col,mk,lab):
    m=[med(r) for r in rows]; lo=[med(r)-float(r['min_s']) for r in rows]; hi=[float(r['max_s'])-med(r) for r in rows]
    ax.errorbar(xs,m,yerr=[lo,hi],fmt=mk+'-',color=col,capsize=1.5,elinewidth=0.6,label=lab)
for p,col,mk in ((8,BL,'o'),(64,OR,'s')): err(a,ex,[get(ct,threads=p,task_cutoff=t) for t in tcs],col,mk,f'{p} threads')
a.axvline(15,color=GR,ls=':',lw=0.8)
a.set_yscale('log'); plain(a,[0.3,0.5,1,2]); a.set_xticks(ex[::1]); a.set_xticklabels([f'{e}' for e in ex])
a.set_xlabel('task cutoff ($\\log_2$ elements)'); a.set_ylabel('sort time (s)'); a.set_title('(a) Task cutoff',fontsize=8)
a.grid(True,which='major',lw=0.3,alpha=0.6); a.legend(loc='center right',frameon=False)
mcs=[16384,131072,1048576,8388608,134217728]; xs=list(range(len(mcs)))
for p,col,mk in ((8,BL,'o'),(64,OR,'s')): err(b,xs,[get(cm,threads=p,merge_cutoff=m_) for m_ in mcs],col,mk,f'{p} threads')
b.set_yscale('log'); plain(b,[0.4,0.6,1,2,3]); b.set_xticks(xs); b.set_xticklabels(['14','17','20','23','off'])
b.set_xlabel('merge cutoff ($\\log_2$; off = serial)'); b.set_title('(b) Merge cutoff',fontsize=8)
b.grid(True,which='major',lw=0.3,alpha=0.6)
names=['V1','V2','V3','V4','GNU']; w=0.36
v={8:[med(get(abl,algo='psort_v1',threads=8)),med(get(v2,algo='psort',threads=8)),med(get(abl,algo='psort',threads=8)),med(get(abl,algo='psort_v4',threads=8)),med(get(abl,algo='gnu_parallel',threads=8))],
   64:[med(get(abl,algo='psort_v1',threads=64)),med(get(v2,algo='psort',threads=64)),med(get(abl,algo='psort',threads=64)),med(get(abl,algo='psort_v4',threads=64)),med(get(abl,algo='gnu_parallel',threads=64))]}
x=np.arange(5)
c.bar(x-w/2,v[8],w,color=BL,label='8 threads'); c.bar(x+w/2,v[64],w,color=OR,label='64 threads')
c.set_yscale('log'); plain(c,[0.2,0.5,1,2,3]); c.set_xticks(x); c.set_xticklabels(names)
c.set_ylim(0.12,4); c.set_title('(c) Versions, $n=10^8$',fontsize=8); c.set_ylabel('sort time (s)')
c.grid(True,axis='y',which='major',lw=0.3,alpha=0.6); c.legend(loc='upper right',frameon=False)
fig.tight_layout(pad=0.4,w_pad=0.8); fig.savefig('fig_cutoffs.pdf'); fig.savefig('fig_cutoffs.png',dpi=130); plt.close(fig)
print('ok')
