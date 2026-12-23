import numpy as np
S=lambda z:1/(1+np.exp(-z))
def gelu(z):
    k=.79788;i=z+.044715*z**3;t=np.tanh(k*i)
    return .5*z*(1+t), .5*(1+t)+.5*z*(1-t*t)*k*(1+3*.044715*z*z)
A={'gelu':gelu,'relu2':lambda z:(np.where(z>0,z*z,0),np.where(z>0,2*z,0)),
'tanh':lambda z:(np.tanh(z),1-np.tanh(z)**2),'silu':lambda z:(z*S(z),S(z)*(1+z*(1-S(z)))),
'linear':lambda z:(z,np.ones_like(z)),'sigmoid':lambda z:(S(z),S(z)*(1-S(z)))}
x=np.linspace(-2,2,128)[:,None]
F={'line':.5*x+.3,'square':x**2,'corner |x|':abs(x),'S-bend':np.tanh(3*x),'wave sin(3x)':np.sin(3*x),'step':(x>0)*1.0}
def fit(f,y,seed):
    r=np.random.default_rng(seed);H=8
    p=[r.normal(0,1,(1,H)),r.normal(0,1,H),r.normal(0,.3,(H,1)),np.zeros(1)]
    m=[0*q for q in p];v=[0*q for q in p]
    for t in range(1,4001):
        h,d=f(x@p[0]+p[1]);e=h@p[2]+p[3]-y
        o=2*e/len(x);gh=(o@p[2].T)*d
        g=[x.T@gh,gh.sum(0),h.T@o,o.sum(0)]
        n=np.sqrt(sum((q*q).sum() for q in g));c=min(1,1/(n+1e-12))
        for i in range(4):
            gi=g[i]*c;m[i]=.9*m[i]+.1*gi;v[i]=.99*v[i]+.01*gi*gi
            p[i]-=.01*(m[i]/(1-.9**t))/(np.sqrt(v[i]/(1-.99**t))+1e-8)
    h,_=f(x@p[0]+p[1]);return float(((h@p[2]+p[3]-y)**2).mean())
print('target',list(A))
for k,y in F.items():
    print(k,['%.5f'%np.median([fit(f,y,s) for s in range(7)]) for f in A.values()],'var %.3f'%y.var())
