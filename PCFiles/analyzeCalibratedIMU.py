#!/usr/bin/env python3
"""Fit IMU calibration, validate causal gravity estimation, replay old data.

Raw counts and host timestamps are never modified. The recording-level cue
labels are for evaluating/tuning the stationary detector, never its input.
Old independent captures have no guaranteed pre-gesture stationary history.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from itertools import product

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, sosfilt, sosfilt_zi, welch, sosfreqz
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation
from numba import njit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
G = 9.80665
A_LSB = .000122
W_LSB = .00875
CHANNELS = ("ax", "ay", "az", "gx", "gy", "gz")
CLASSES = ("circle", "square", "triangle", "stroke", "idle")
CUTOFFS = (3, 5, 8, 10, 15, 20, 30, 40)


def csv_out(path, rows):
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def accepted_files(session):
    result = {}
    for p in sorted(session.glob("*/*/*.json")):
        m = json.loads(p.read_text())
        f = p.parent / m["csv"]
        if (m["status"] == "accepted" and f.is_file()
                and p.parent.name == m["task"]["id"]
                and f == p.with_suffix(".csv")
                and m["quality"]["sequence_verified"]
                and not any(m["stream_errors"].values())):
            result[m["task"]["id"]] = (f, m)
    expected = {t["id"] for t in json.loads((session/"session.json").read_text())["tasks"]}
    if expected - result.keys():
        raise ValueError(f"Missing consistent accepted recordings: {expected-result.keys()}")
    return result


def read_counts(p):
    with p.open() as f:
        if f.readline().strip() != "time_s," + ",".join(CHANNELS):
            raise ValueError("Unsupported CSV format")
    z = np.loadtxt(p, delimiter=",", skiprows=1)
    if len(z) < 3 or not np.isfinite(z).all() or np.any(np.diff(z[:, 0]) < 0):
        raise ValueError("Invalid data or host timestamps")
    return z


def host_rate(t):
    idx = np.flatnonzero(np.r_[np.diff(t)>0, True])
    idx = idx[np.linspace(0, len(idx)-1, min(24,len(idx)), dtype=int)]
    dt = t[idx][None,:]-t[idx][:,None]
    di = idx[None,:]-idx[:,None]
    return np.median(di[dt >= (t[idx[-1]]-t[idx[0]])/2]/dt[dt >= (t[idx[-1]]-t[idx[0]])/2])


def fit_calibration(records):
    poses = [(m["task"], np.asarray(m["quality"]["settled_mean_accel_g"]))
             for _, m in records.values() if m["task"]["stage"] == "pose"]
    x = np.array([a for _,a in poses])
    axis = np.array(["xyz".index(t["axis"]) for t,_ in poses])
    sign = np.array([t["sign"] for t,_ in poses])
    rep = np.array([t["repetition"] for t,_ in poses])

    def diagonal(mask):
        p = np.array([x[mask & (axis==i) & (sign==1),i].mean() for i in range(3)])
        n = np.array([x[mask & (axis==i) & (sign==-1),i].mean() for i in range(3)])
        return np.r_[(p+n)/2,(p-n)/2]

    def error(z,c):
        return np.linalg.norm((z-c[:3])/c[3:],axis=1)-1

    def fit(mask):
        return least_squares(lambda c:error(x[mask],c),diagonal(mask),
                             bounds=([-0.2]*3+[.8]*3,[.2]*3+[1.2]*3)).x

    c = fit(np.ones(len(x),bool))
    table = []
    for p,m in records.values():
        if m["task"]["stage"]=="table":
            z=read_counts(p)
            table.append(z[(z[:,0]>=2)&(z[:,0]<=z[-1,0]-2),1:])
    gyro = np.median([z[:,3:].mean(0) for z in table],axis=0)*W_LSB
    crossval=[]
    for k in np.unique(rep):
        crossval.extend(error(x[rep==k],fit(rep!=k)))
    return c,gyro,dict(accel_bias_counts=(c[:3]/A_LSB).tolist(),
        accel_scale_multiplier=(1/c[3:]).tolist(), gyro_bias_dps=gyro.tolist(),
        gyro_bias_counts=(gyro/W_LSB).tolist(),
        pose_norm_rms_mg=float(1000*np.sqrt(np.mean(error(x,c)**2))),
        heldout_pose_norm_rms_mg=float(1000*np.sqrt(np.mean(np.asarray(crossval)**2))),
        table_gravity_norm_error_mg=(1000*error(np.array([z[:,:3].mean(0)*A_LSB for z in table]),c)).tolist())


def physical(z,c):
    return (z[:,1:4]*A_LSB-c[:3])/c[3:],z[:,4:]*W_LSB


def rolling(x,L):
    # Trailing windows only, no centered/future samples.
    n=len(x); end=np.arange(1,n+1); start=np.maximum(0,end-L)
    cs=np.vstack((np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)))
    return (cs[end]-cs[start])/(end-start)[:,None]


def features(a,w,gyro,fs):
    L=round(.25*fs)
    am=rolling(a,L)
    ar=np.sqrt(np.maximum(0,rolling(np.sum(a*a,axis=1)[:,None],L)[:,0]-np.sum(am*am,axis=1)))
    wr=np.sqrt(rolling(np.sum((w-gyro)**2,axis=1)[:,None],L)[:,0])
    mag=np.abs(np.linalg.norm(am,axis=1)-1)
    return wr,ar,mag


@njit
def dwell_gate(wr,ar,mag,fs,wt,at,mt,dwell):
    gate=np.zeros(len(wr),np.bool_)
    n=0
    for i in range(len(wr)):
        if i>=int(.25*fs) and wr[i]<=wt and ar[i]<=at and mag[i]<=mt:
            n+=1
        else:
            n=0
        gate[i]=n>=round(dwell*fs)
    return gate


@njit
def propagate(a,w,gyro,fs,gate,strict,tau,init_n,confidence_features,motion_tau):
    """Body-frame gravity, midpoint gyro, normalized first-order cross product.

    During initialization gravity is estimated by gyro-aligning acceleration samples. Warmup samples are flagged invalid
    by callers; the old captures may violate the stationarity assumption. For normal operation each step
    uses only current/past input; no quaternion or world frame is required.
    """
    n=len(a)
    out=np.zeros((n,3))
    grav=np.zeros((n,3))
    wb=np.zeros((n,3))
    bias=gyro.copy()
    # Accumulate acceleration in the current body frame, including startup rotations.
    g=np.zeros(3)
    for i in range(init_n):
        if i:
            omega=(.5*(w[i]+w[i-1])-bias)*(np.pi/180/fs)
            g-=np.cross(omega,g)
        g+=a[i]
    g/=np.linalg.norm(g)
    gain=1-np.exp(-1/(fs*tau)) if tau>0 else 0.
    motion_gain=1-np.exp(-1/(fs*motion_tau)) if motion_tau>0 else 0.
    bgain=1-np.exp(-1/(fs*30.))
    # Backfill warmup with NaN rather than claim causal output before init.
    for i in range(init_n):
        out[i,:]=np.nan;grav[i,:]=np.nan;wb[i,:]=np.nan
    for i in range(init_n,n):
        if strict[i]:
            bias+=bgain*(w[i]-bias)
        omega=(.5*(w[i]+w[i-1])-bias)*(np.pi/180/fs)
        g-=np.cross(omega,g)
        g/=np.linalg.norm(g)
        an=np.linalg.norm(a[i])
        if an>1e-8 and abs(an*an-1)<.16:
            wr,ar,mag,mean_n2=confidence_features[i]
            target=a[i]/an
            e=np.linalg.norm(target-g)
            conf=max(0.,1-(wr/16)**2)*max(0.,1-(ar/.10)**2)
            conf*=max(0.,1-((mean_n2-1)/.16)**2)
            conf*=max(0.,1-((an*an-1)/.16)**2)*max(0.,1-(e/.10)**2)
            quiet=gate[i] and wr<4 and ar<.025 and mag<.02
            if quiet:
                conf=max(conf,1. if i<round(2.5*fs) else .05)
            g+=(gain if quiet else motion_gain)*conf*(target-g)
            g/=np.linalg.norm(g)
        grav[i]=g
        out[i]=a[i]-g
        wb[i]=w[i]-bias
    return out,grav,wb


def masks(meta,n,fs):
    # Cues are approximate labels: exclude 0.5 s following and preceding them.
    rest=np.zeros(n,bool); motion=rest.copy()
    for ph in meta["phases"]:
        i=ph["first_row"]+round(.5*fs)
        j=ph["end_row_exclusive"]-round(.5*fs)
        if ph["label"].startswith(("idle","stationary")):
            rest[i:j]=True
        else:
            motion[i:j]=True
    return rest,motion


def gate_for(rec,settings):
    return dwell_gate(*rec["features"],rec["fs"],*settings)


def gate_scores(records,settings):
    rates=[]
    for r in records:
        g=gate_for(r,settings); rest,motion=r["rest"],r["motion"]
        if rest.any() and motion.any():
            rates.append([g[rest].mean(),g[motion].mean()])
    return np.mean(rates,axis=0)


def apply(rec,gyro,settings,tau,init_s,adaptive=True,motion_tau=None):
    fs=rec["fs"]; a,w=rec["a"],rec["w"]
    gate=gate_for(rec,settings)
    strict=dwell_gate(*rec["features"],fs,.4,.008,.015,.7) if adaptive else np.zeros(len(a),bool)
    n0=max(2,round(init_s*fs))
    if n0>=len(a): raise ValueError("Capture too short for initialization")
    linear,gravity,wc=propagate(a,w,gyro,fs,gate,strict,tau,n0,np.ascontiguousarray(np.column_stack((*rec["features"],np.sum(rolling(a,round(.25*fs))**2,axis=1)))),motion_tau if motion_tau is not None else tau)
    return linear,gravity,wc,gate,strict,n0


def settled_score(rec,linear,n0):
    # Compare only the last second of each instructed idle phase after warmup.
    scores=[]
    for p in rec["meta"]["phases"]:
        if p["label"].startswith(("idle","stationary")):
            hi=p["end_row_exclusive"]
            lo=max(n0,p["first_row"],hi-round(rec["fs"]))
            if hi-lo>10:
                v=linear[lo:hi]
                scores.append(G*np.linalg.norm(np.mean(v,axis=0)))
    return scores


def causal_filter(x,fs,fc):
    sos=butter(4,fc,fs=fs,output="sos")
    return sosfilt(sos,x,axis=0,zi=sosfilt_zi(sos)[:,:,None]*x[0][None,None,:])[0]


def psd(x,fs):
    L=min(round(fs),len(x))
    return welch(x,fs=fs,window="hann",nperseg=L,noverlap=L//2,
                 detrend="constant",axis=0)


def bandwidth(x,fs,noise):
    f,p=psd(x,fs)
    nf,npow=noise
    # Matched physical units and frequency bins; use measured table noise
    # as a floor, not as a claim that every excess bin is useful motion.
    floor=np.column_stack([np.interp(f,nf,npow[:,i]) for i in range(6)])
    e=np.maximum(p-floor,0); total=e.sum(0)
    c=np.cumsum(e,axis=0)/np.maximum(total,1e-30)
    f95=np.array([f[np.searchsorted(c[:,i],.95).clip(0,len(f)-1)] for i in range(6)])
    f99=np.array([f[np.searchsorted(c[:,i],.99).clip(0,len(f)-1)] for i in range(6)])
    return f,p,f95,f99



def retrospective_trajectory(a,w,fs):
    """Diagnostic only: offline endpoint gravity, assumed zero end velocity.

    Same gyro propagation and endpoint rule for calibrated and uncalibrated
    data; unlike live compensation, this uses future samples. No shape fitting.
    """
    dt=1/fs
    d=Rotation.from_rotvec(.5*(w[1:]+w[:-1])*np.pi/180*dt)
    q=Rotation.identity(); qs=np.empty((len(a),4));qs[0]=q.as_quat()
    for i,dr in enumerate(d):
        q=q*dr;qs[i+1]=q.as_quat()
    ref=Rotation.from_quat(qs).apply(a)
    k=max(3,round(.2*fs))
    up=ref[-k:].mean(0);up/=np.linalg.norm(up)
    world=(ref-up)*G
    v=cumulative_trapezoid(world,dx=dt,axis=0,initial=0)
    p=cumulative_trapezoid(v,dx=dt,axis=0,initial=0)
    v0=v-np.linspace(0,1,len(v))[:,None]*v[-1]
    pc=cumulative_trapezoid(v0,dx=dt,axis=0,initial=0)
    return p,pc


def trajectory_from_live(lin,w,fs,cutoff=None):
    """Rotate compensated body-frame acceleration into a fixed frame.

    Zero initial/final velocity is an offline visualization assumption;
    the live preprocessing itself neither integrates position nor uses it.
    """
    dt=1/fs
    if cutoff is not None:
        lin=causal_filter(lin,fs,cutoff)
        w=causal_filter(w,fs,cutoff)
    d=Rotation.from_rotvec(.5*(w[1:]+w[:-1])*np.pi/180*dt)
    q=Rotation.identity(); qs=np.empty((len(w),4));qs[0]=q.as_quat()
    for i,dr in enumerate(d):
        q=q*dr;qs[i+1]=q.as_quat()
    world=Rotation.from_quat(qs).apply(lin)
    v=cumulative_trapezoid(world,dx=dt,axis=0,initial=0)
    v-=np.linspace(0,1,len(v))[:,None]*v[-1]
    return cumulative_trapezoid(v,dx=dt,axis=0,initial=0)


def plot_paths(out,name,paths,title):
    # All panels share one PCA plane, scale, and origin. No target fitting.
    ref=paths[0][1]
    _,_,vt=np.linalg.svd(ref-ref.mean(0),full_matrices=False)
    uv=[(label,p@vt[:2].T) for label,p in paths]
    all_uv=np.concatenate([p for _,p in uv])
    lo=all_uv.min(0);hi=all_uv.max(0); span=max(np.max(hi-lo),.02)*1.12
    center=(lo+hi)/2
    fig,axes=plt.subplots(1,len(paths),figsize=(3.6*len(paths),4.3),squeeze=False)
    for ax,(label,p) in zip(axes[0],uv):
        ax.plot(*p.T,lw=1.6);ax.scatter(*p[0],s=22,c="green",label="Start")
        ax.scatter(*p[-1],marker="x",c="red",label="End")
        ax.set(xlim=(center[0]-span/2,center[0]+span/2),
               ylim=(center[1]-span/2,center[1]+span/2),
               xlabel="PCA U (m)",ylabel="PCA V (m)",title=label)
        ax.set_aspect("equal");ax.grid(alpha=.22);ax.legend(loc="best",fontsize=7)
    fig.suptitle(title,fontsize=10);fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=140);plt.close(fig)
    # Export projected paths for quantitative comparison / independent plotting.
    for i,(label,p) in enumerate(uv):
        np.savetxt(out/(name+f"_{i+1}.csv"),p,delimiter=",",header="u_m,v_m",comments="")
    return uv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session",type=Path,required=True)
    parser.add_argument("--data",type=Path,default=ROOT/"Data")
    parser.add_argument("--output",type=Path,default=ROOT/"AnalysisResults"/datetime.now().strftime("calibrated_%Y%m%d_%H%M%S"))
    args=parser.parse_args(); out=args.output
    out.mkdir(parents=True,exist_ok=False)
    files=accepted_files(args.session)
    c,gyro,cal=fit_calibration(files)
    print("CALIBRATION",json.dumps(cal),flush=True)
    blocks=[]
    for key,(path,meta) in files.items():
        stage=meta["task"]["stage"]
        if stage=="pose":continue
        z=read_counts(path); fs=meta["quality"]["host_rate_hz"]
        a,w=physical(z,c)
        rest,motion=masks(meta,len(z),fs)
        blocks.append(dict(key=key,stage=stage,rep=meta["task"]["repetition"],fs=fs,
            a=a,w=w,features=features(a,w,gyro,fs),rest=rest,motion=motion,meta=meta,
            clipped=int(np.sum(np.abs(z[:,1:])>=32700))))
    # Tune on the first two repetitions. The third gesture block of each
    # class is held out from threshold/time-constant selection.
    train=[r for r in blocks if r["stage"]=="gesture" and r["rep"]<3 and not r["clipped"]]
    held=[r for r in blocks if r["stage"]=="gesture" and r["rep"]>=3]
    sweep=[]
    for settings in product((1.5,2.5,4.,6.,8.),(.01,.02,.035,.05),(.02,.04,.06),(.3,.5,.75)):
        rest,motion=gate_scores(train,settings)
        sweep.append((rest,motion,settings))
    feasible=[z for z in sweep if z[1]<=.05]
    if not feasible:feasible=sorted(sweep,key=lambda z:z[1])[:10]
    # Prefer true quiet coverage while keeping correction rare within GO cues.
    rest,motion,settings=max(feasible,key=lambda z:z[0]-.5*z[1])
    print("GATE",settings,"train rest/GO",rest,motion,"heldout",gate_scores(held,settings),flush=True)
    rows=[]
    for tau in (0.,.2,.5,1.,2.,5.):
        vals=[]
        for r in train:
            lin,_,_,_,_,n0=apply(r,gyro,settings,tau,1.,True)
            vals.extend(settled_score(r,lin,n0))
        rows.append(dict(tau_s=tau,train_idle_mean_residual_mps2=float(np.median(vals))))
    tau=min(rows,key=lambda r:r["train_idle_mean_residual_mps2"])["tau_s"]
    print("TAU",rows,"selected",tau,flush=True)
    csv_out(out/"gravity_tau_sweep.csv",rows)
    cal.update(sample_rate_hz=float(np.median([r["fs"] for r in blocks])),
        gate_gyro_rms_dps=settings[0],gate_accel_variation_g=settings[1],
        gate_accel_norm_error_g=settings[2],gate_dwell_s=settings[3],
        gate_window_s=.25,gravity_tau_s=tau,gyro_bias_tau_s=30.,
        gyro_bias_update_gyro_rms_dps=.4,gyro_bias_update_accel_variation_g=.008,
        gyro_bias_update_accel_norm_error_g=.015,gyro_bias_update_dwell_s=.7)
    (out/"calibration.json").write_text(json.dumps(cal,indent=2)+"\n")
    # Separate cue-based evaluation, no labels supplied to estimator.
    validation=[]; table_psd=[]; motion_segments=[]
    viz=out/"Trajectories";viz.mkdir()
    live_paths=[]
    for r in blocks:
        fixed,*_,n0=apply(r,gyro,settings,0.,1.,False)
        lin,grav,wc,gate,strict,n0=apply(r,gyro,settings,tau,1.,True)
        x=np.column_stack((lin*G,wc)); valid=x[n0:]; fs=r["fs"]
        filtered=causal_filter(valid,fs,5.)
        end=slice(-round(fs),None)
        end_fixed=float(G*np.linalg.norm(np.nanmean(fixed[end],0)))
        end_live=float(G*np.linalg.norm(np.nanmean(lin[end],0)))
        row=dict(task=r["key"],stage=r["stage"],repetition=r["rep"],
                 clipped_values=r["clipped"],gate_pct=100*gate.mean(),
                 gyro_update_pct=100*strict.mean(),end_fixed_mean_mps2=end_fixed,
                 end_live_mean_mps2=end_live,
                 end_live_5Hz_rms_mps2=float(np.sqrt(np.mean(np.sum(filtered[end,:3]**2,axis=1)))))
        validation.append(row)
        if r["stage"]=="table":
            table_psd.append(psd(valid,fs))
        if r["stage"]=="gesture":
            for ph in r["meta"]["phases"]:
                if ph["label"].startswith(("circle","square","triangle","stroke")):
                    i,j=ph["first_row"],ph["end_row_exclusive"]
                    motion_segments.append((r,ph["label"].split("_")[0],x[i:j]))
                    # Include 0.3 s of the following rest for causal filter tail.
                    k=min(len(x),j+round(.3*fs))
                    base=trajectory_from_live(x[i:k,:3],x[i:k,3:],fs)
                    # Filtering runs continuously before window extraction.
                    lp=trajectory_from_live(filtered[i-n0:k-n0,:3],filtered[i-n0:k-n0,3:],fs)
                    live_paths.append(dict(dataset="continuous",file=r["key"]+"_"+ph["label"],
                        endpoint_m=np.linalg.norm(base[-1]),lp5_endpoint_m=np.linalg.norm(lp[-1])))
                    plot_paths(viz,r["key"]+"_"+ph["label"],[("Full live compensation",base),("Causal 5 Hz",lp)],
                               r["key"]+" | "+ph["label"]+" | assumed zero end velocity")
        if r["stage"]=="gesture" or r["stage"]=="rotation":
            t=np.arange(len(x))/fs
            fig,ax=plt.subplots(2,1,figsize=(11,6),sharex=True)
            ax[0].plot(t,np.linalg.norm(fixed,axis=1)*G,label="Gyro propagation")
            ax[0].plot(t,np.linalg.norm(lin,axis=1)*G,label="Gated compensation",alpha=.8)
            ax[0].set_ylabel("Linear acceleration (m/s²)");ax[0].legend()
            ax[1].plot(t,grav);ax[1].fill_between(t,-1,1,where=gate,alpha=.12,label="Gravity correction enabled")
            ax[1].set(xlabel="Time (s)",ylabel="Gravity vector (g)");ax[1].legend()
            for a0 in ax:a0.grid(alpha=.2)
            fig.suptitle(r["key"]);fig.tight_layout();fig.savefig(out/(r["key"]+"_gravity.png"),dpi=120);plt.close(fig)
    csv_out(out/"continuous_validation.csv",validation)
    f=table_psd[0][0]
    noise=(f,np.median([np.column_stack([np.interp(f,ff,pp[:,i]) for i in range(6)]) for ff,pp in table_psd],axis=0))
    bandwidth_rows=[]; filter_rows=[]; quality=[]; prior_counts={}; trajectories=[]; noise_rows=[]
    # Previous dataset: replay with explicitly uncertain startup. Warmup
    # discarded for PSD; save all samples with valid flag, raw untouched.
    prev=out/"previous_compensated";prev.mkdir()
    for cls in CLASSES:
        for path in sorted((args.data/cls).glob("*.csv")):
            try:
                z=read_counts(path);fs=host_rate(z[:,0])
                if not 740<fs<825:raise ValueError(f"Unexpected rate {fs:.2f} Hz")
                if np.mean(np.abs(z[:,1:])>=32700)>.001:raise ValueError("Near saturation >0.1%")
                if np.mean(np.all(np.diff(z[:,1:],axis=0)==0,axis=1))>.10:raise ValueError("Excessive repeats")
            except ValueError as exc:
                quality.append(dict(file=path.name,class_name=cls,status="rejected",reason=str(exc),fs_hz="",startup_rest=""))
                continue
            a,w=physical(z,c);r=dict(a=a,w=w,fs=fs,features=features(a,w,gyro,fs))
            lin,grav,wc,gate,strict,n0=apply(r,gyro,settings,tau,.2,True)
            # Startup assessment uses only the 0.2-s initialization interval.
            start_rest=bool(np.sqrt(np.mean(np.sum((w[:n0]-gyro)**2,axis=1)))<=settings[0] and
                np.sqrt(np.mean(np.sum((a[:n0]-a[:n0].mean(0))**2,axis=1)))<=settings[1] and
                abs(np.linalg.norm(a[:n0].mean(0))-1)<=settings[2])
            x=np.column_stack((lin*G,wc));t=np.arange(len(z))/fs
            valid=x[n0:]
            filtered=np.vstack((np.full((n0,6),np.nan),causal_filter(valid,fs,5.)))
            np.savetxt(prev/path.name,np.column_stack((t,np.arange(len(t))>=n0,a*G,w-gyro,grav*G,x,filtered,gate)),
                delimiter=",",header="time_s,valid,"+",".join("cal_"+k for k in CHANNELS)+",gravity_x_mps2,gravity_y_mps2,gravity_z_mps2,"+
                ",".join("comp_"+k for k in CHANNELS)+","+",".join("lp5_"+k for k in CHANNELS)+",gravity_gate",comments="",fmt="%.8g")
            quality.append(dict(file=path.name,class_name=cls,status="accepted",reason="startup unconfirmed" if not start_rest else "",fs_hz=fs,startup_rest=start_rest))
            prior_counts[cls]=prior_counts.get(cls,0)+1
            if cls!="idle":
                # Offline trajectory comparison isolates calibration, using
                # identical endpoint assumptions and the same projection.
                p0,q0=retrospective_trajectory(z[:,1:4]*A_LSB,z[:,4:]*W_LSB-gyro,fs)
                p1,q1=retrospective_trajectory(a,w-gyro,fs)
                trajectories.append(dict(file=path.name,class_name=cls,
                    uncalibrated_endpoint_m=np.linalg.norm(p0[-1]),
                    calibrated_endpoint_m=np.linalg.norm(p1[-1]),
                    uncalibrated_drift_corrected_endpoint_m=np.linalg.norm(q0[-1]),
                    calibrated_drift_corrected_endpoint_m=np.linalg.norm(q1[-1]),
                    trajectory_rms_change_m=np.sqrt(np.mean(np.sum((q0-q1)**2,axis=1)))))
                live=trajectory_from_live(valid[:,:3],valid[:,3:],fs)
                lp=trajectory_from_live(filtered[n0:,:3],filtered[n0:,3:],fs)
                live_paths.append(dict(dataset="previous",file=path.stem,endpoint_m=np.linalg.norm(live[-1]),lp5_endpoint_m=np.linalg.norm(lp[-1])))
                plot_paths(viz,path.stem,[("Gyro bias only (offline)",q0),("Full calibration (offline)",q1),
                    ("Live gravity (after startup)",live),("Live gravity + causal 5 Hz",lp)],
                    path.name+" | startup rest="+str(start_rest)+" | offline velocity correction")
                if prior_counts[cls]==1:
                    _,_,vt=np.linalg.svd(q1-q1.mean(0),full_matrices=False)
                    fig,ax=plt.subplots(figsize=(6,6))
                    for p0_,label in [(q0,"Gyro bias only"),(q1,"Full calibration")]:
                        uv=p0_@vt[:2].T
                        ax.plot(*uv.T,label=label);ax.scatter(*uv[0],s=20);ax.scatter(*uv[-1],marker="x")
                    ax.set(xlabel="PCA U (m)",ylabel="PCA V (m)",title=cls+" | offline endpoint assumptions")
                    ax.axis("equal");ax.grid(alpha=.2);ax.legend();fig.tight_layout()
                    fig.savefig(out/("trajectory_"+cls+".png"),dpi=140);plt.close(fig)
                for label,v in [("raw",np.column_stack((z[n0:,1:4]*A_LSB*G,z[n0:,4:]*W_LSB))),("compensated",valid)]:
                    f,p,f95,f99=bandwidth(v,fs,noise)
                    for i,k in enumerate(CHANNELS):
                        bandwidth_rows.append(dict(dataset="previous",split="exploratory",file=path.name,class_name=cls,stream=label,axis=k,F95_Hz=f95[i],F99_Hz=f99[i],startup_rest=start_rest))
                for fc in CUTOFFS:
                    y=causal_filter(valid,fs,fc)
                    # Spectral RMS retention isolates magnitude attenuation
                    # from group delay. Causal filtering is separately exported.
                    f,p=psd(valid,fs)
                    _,h=sosfreqz(butter(4,fc,fs=fs,output="sos"),worN=f,fs=fs)
                    ret=np.sqrt(np.sum(p*abs(h[:,None])**2,axis=0)/np.maximum(p.sum(0),1e-30))
                    for i,k in enumerate(CHANNELS):
                        filter_rows.append(dict(dataset="previous",split="exploratory",file=path.name,class_name=cls,axis=k,cutoff_Hz=fc,rms_retention=ret[i]))
            if prior_counts[cls]==1:
                fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
                ax[0].plot(t,a*G);ax[0].set_ylabel("Calibrated specific force (m/s²)")
                ax[1].plot(t,x[:,:3],alpha=.3);ax[1].plot(t,filtered[:,:3]);ax[1].set(xlabel="Time (s)",ylabel="Linear accel / 5 Hz (m/s²)")
                for q in ax:q.axvspan(0,n0/fs,alpha=.13,color="gray");q.grid(alpha=.2)
                fig.suptitle(f"{cls}: {path.name} | startup rest={start_rest}");fig.tight_layout();fig.savefig(out/("previous_"+cls+".png"),dpi=130);plt.close(fig)
    # Continuous captures have known pre-roll, so they are preferred for
    # compensated bandwidth design. Exclude clipped blocks from design.
    for r,cls,x in motion_segments:
        if r["clipped"]:continue
        fs=r["fs"]; f,p,f95,f99=bandwidth(x,fs,noise)
        for i,k in enumerate(CHANNELS):
            bandwidth_rows.append(dict(dataset="continuous",split="design" if r["rep"]<3 else "heldout",file=r["key"],class_name=cls,stream="compensated",axis=k,F95_Hz=f95[i],F99_Hz=f99[i],startup_rest="cue"))
        for fc in CUTOFFS:
            _,h=sosfreqz(butter(4,fc,fs=fs,output="sos"),worN=f,fs=fs)
            ret=np.sqrt(np.sum(p*abs(h[:,None])**2,axis=0)/np.maximum(p.sum(0),1e-30))
            for i,k in enumerate(CHANNELS):
                filter_rows.append(dict(dataset="continuous",split="design" if r["rep"]<3 else "heldout",file=r["key"],class_name=cls,axis=k,cutoff_Hz=fc,rms_retention=ret[i]))
    for r in blocks:
        if r["stage"] not in ("table","hand"):continue
        lin,_,wc,_,_,n0=apply(r,gyro,settings,tau,1.,True)
        x=np.column_stack((lin[n0:]*G,wc[n0:]))
        f,p=psd(x,r["fs"])
        for fc in CUTOFFS:
            _,h=sosfreqz(butter(4,fc,fs=r["fs"],output="sos"),worN=f,fs=r["fs"])
            db=10*np.log10(np.maximum(p.sum(0),1e-30)/np.maximum(np.sum(p*abs(h[:,None])**2,axis=0),1e-30))
            for i,k in enumerate(CHANNELS):
                noise_rows.append(dict(task=r["key"],stage=r["stage"],axis=k,cutoff_Hz=fc,attenuation_db=db[i]))
    csv_out(out/"trajectory_calibration_comparison.csv",trajectories)
    csv_out(out/"live_trajectory_summary.csv",live_paths)
    csv_out(out/"noise_filter_sweep.csv",noise_rows)
    csv_out(out/"previous_quality.csv",quality);csv_out(out/"bandwidth.csv",bandwidth_rows)
    csv_out(out/"filter_sweep.csv",filter_rows)
    print("PREVIOUS ACCEPTED",prior_counts,flush=True)
    print("OUTPUT",out,flush=True)


if __name__=="__main__":
    main()
