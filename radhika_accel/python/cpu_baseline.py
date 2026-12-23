# CPU baseline: same int8 model in numpy (vectorised) and in a naive Python loop; checks vs golden.
import numpy as np, time, os
d = np.load(os.path.join(os.path.dirname(__file__), "..", "sim", "model.npz"))
W1,W2,b1,b2,S = d["W1q"],d["W2q"],d["b1q"],d["b2q"],int(d["SHIFT1"])
X = np.round(d["Xte"][:100]*127/16.0).astype(np.int32)
def np_inf(x):
    h = np.clip(np.maximum(W1@x+b1,0)>>S,0,127); return int((W2@h+b2).argmax())
def loop_inf(x):
    h=[min(max(sum(int(x[i])*int(W1[n,i]) for i in range(64))+int(b1[n]),0)>>S,127) for n in range(32)]
    o=[sum(h[i]*int(W2[n,i]) for i in range(32))+int(b2[n]) for n in range(10)]; return o.index(max(o))
for name,f in (("numpy",np_inf),("python loop",loop_inf)):
    t=time.perf_counter(); 
    for _ in range(20): r=[f(x) for x in X]
    dt=(time.perf_counter()-t)/20/len(X)
    print(f"{name:12s}: {dt*1e6:9.1f} us/image")
gold=[int(l,16) for l in open(os.path.join(os.path.dirname(__file__),"..","sim","golden.hex")).read().split()]
print("numpy matches golden:", [np_inf(x) for x in X]==gold)
