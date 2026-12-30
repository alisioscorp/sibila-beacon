#!/usr/bin/env python3
"""
Sibila® Beacon - known-answer tests of beacon_pilot_analysis.py on synthetic sources (reads no data, writes nothing).
Copyright (c) 2026 Alisios Corporation. Licensed under the Alisios Open Non-Commercial License (AONCL) v1.0. See LICENSE.
Author:  Ángel G. Muñoz, PhD, Chief Science Officer, Alisios Corporation
Contact: angel.g.munoz@alisioscorporation.com
Host: any. Prints each score beside the value expected from the way the source was built. About 2 min.
"""
import sys
if "--help" in sys.argv: print(__doc__); sys.exit()
import numpy as np, beacon_pilot_analysis as B
r=np.random.default_rng(1); n=260_000
pub=np.sort(r.integers(0,13*4320,n)*20.0)
C=dict(n=20000,g=200,it=200)
def T(lat,lon): return {"lat":lat.astype("f4"),"lon":lon.astype("f4"),"pub":pub}
box=(-64,-32,0,32)
lat=r.random(n)*32; lon=-64+r.random(n)*32
A=np.ones(n,bool)
def show(t,R,exp):
    print(t); 
    for s,x in R["scales"].items(): print("  ",s,{k:tuple(round(v[q],2) for q in("average","guess","worst","hit") if q in v) for k,v in x.items() if k[0]=="A"},"expected",exp(float(s)))
H=lambda s:round(np.log2(1024/s**2),2)
show("uniform",B.Positions(T(lat,lon),A,None,None,box).run(C,(1,3,5,8),(3,8)),H)
i=np.arange(n); k=i%4==3; p=i.copy(); p[k]-=3
show("planted",B.Positions(T(lat[p],lon[p]),A,None,None,box).run(C,(1,3,5,8),(3,8)),lambda s:round(.75*(H(s)+np.log2(4/3))+.25*np.log2(12),2))
# one fixed cell with 1/2 of flashes, half uniform: guess ~1 bit
h=r.random(n)<.5; la=np.where(h,10.01+r.random(n)*.04,lat); lo=np.where(h,-49.99+r.random(n)*.04,lon)
P=B.Positions(T(la,lo),A,None,None,box); show("half in one cell",P.run(C,(3,8),(3,8)),lambda s:round(.5*1+.5*(H(s)+1),2))
# normalisation: all components sum to 1 over the box
l=3; gy,gx=np.meshgrid(np.arange(48,64),np.arange(64,80),indexing="ij"); q=np.full(256,150000)
M,lab=P.comps(gy.ravel(),gx.ravel(),l,q); print("sum over cells min/max",(M*4).sum(0).min(),(M*4).sum(0).max())
# forecast attacker: forecast concentrated where flashes fall this hour
Hh=13*24; F=np.zeros((Hh,128,128),"f4"); hy=r.integers(0,128,Hh); hx=r.integers(0,128,Hh); F[np.arange(Hh),hy,hx]=1
hh=(pub//3600).astype(int); la=hy[hh]*.25+r.random(n)*.25; lo=-64+hx[hh]*.25+r.random(n)*.25
g=r.random(n)<.5; la=np.where(g,la,lat); lo=np.where(g,lo,lon)
fc=(F,(96*4,(192-64)*4)); show("half follow forecast (A4 should use it)",B.Positions(T(la,lo),A,None,fc,box).run(C,(5,6),(6,)),lambda s:round(1+.5*(H(s)),2) if s==.25 else "")
v=r.integers(0,65536,n); 
S=lambda t,v,b,x=False:print(t,{k:{q:round(z,2) for q,z in w.items() if q!="days"} for k,w in B.scalar(v,pub,b,C,x).items()})
S("uniform 16 bit",v,16); w=v.copy(); w[k]=v[i[k]-1]+7&65535; S("16 bit, 1 in 4 = previous+7 (exp %.2f)"%(.75*16.415+.25*2),w,16); S("byte",v&255,8,True)
b=np.where(r.random(n)<.25,77,v&255); S("byte, 77 in 1/4 (guess 1.98)",b,8,True)
