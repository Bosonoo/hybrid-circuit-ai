"""Estimate all coefficients from the demonstrations and perturbed returns."""
import sys
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import linocut_cell as cell
from linocut_lesson import course,STEPS

RIDGE=1.e-4


def stamp(array):
    return sha256(array.tobytes()).hexdigest()


def fit(i):
    assert i in (1,2,3) and STEPS==cell.BEATS
    target=course()
    frame=cell.contacts(i)
    t=np.arange(STEPS)[:,None]/STEPS
    f=(2*np.pi*t)*np.arange(1,cell.BANDS+1)[None]
    wave=np.column_stack((np.ones_like(t),t,np.stack((np.cos(f),np.sin(f)),2).reshape(STEPS,-1)))
    assert wave.shape==(STEPS,cell.DIM)
    left=np.linalg.solve(wave.T@wave+RIDGE*np.eye(cell.DIM),wave.T)
    gain=frame.T @ (left@target).reshape(cell.WIDTH,-1)
    rng=np.random.default_rng(1812146+i)
    offset=rng.normal(0,3.,size=(cell.WIDTH*STEPS,2))
    feedback=np.linalg.solve(offset.T@offset+RIDGE*np.eye(2),offset.T@(.85*offset))
    params=np.r_[gain.ravel(),feedback.ravel()].astype("<f4")
    assert np.isfinite(params).all() and params.shape==(cell.COUNT,)
    prediction=wave @ (frame @ params[:-4].reshape(cell.WIDTH,-1)).reshape(cell.WIDTH,-1,5)
    proof=dict(seed=i,trajectory=stamp(target),coil=stamp(frame),params=stamp(params),n=len(params),
           ticks=STEPS,exposures=cell.WIDTH*STEPS,values=cell.DIM,teacher=stamp(offset),
           fit_error=((target-prediction)**2).mean(axis=(0,1)).tolist(),
           gain=feedback.tolist(),ridge=RIDGE)
    return params,proof
