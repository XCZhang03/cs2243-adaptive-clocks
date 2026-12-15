import numpy as np, scipy.ndimage as nd
z = np.load("/n/netscratch/ydu_lab/Lab/runhanhuang/cs2243-adaptive-clocks/data/ssh2020a/ssh2020a_prepped.npz")
ssh = z["ssh"].astype(np.float64); mu = ssh[93:].mean(0); x = (ssh - mu) / (ssh[93:] - mu).std()
def st(a, lab):
    big = nd.uniform_filter(a, size=(1, 40, 40), mode="nearest")
    print(f"{lab:10s} rms {np.sqrt((a**2).mean()):.3f}  large-scale(2deg) rms {np.sqrt((big**2).mean()):.3f}  small {np.sqrt(((a-big)**2).mean()):.3f}  domain-mean {np.abs(a.mean((1,2))).mean():.3f}")
st(x[21:63], "eval")
st(x[93:183], "train Jan-Mar")
st(x[183:275], "train Apr-Jun")
st(x[275:365], "train Jul-Sep")
st(x[0:21], "spinup")
