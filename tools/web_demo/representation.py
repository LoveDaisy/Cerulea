"""Compact total-field geometry and display quadrature, not a physical backend.

Legacy probe configurations remain readable. Production choices are explicit in
run specifications and manifests; no frozen research data is modified.
"""
from __future__ import annotations
import zlib
import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator
from skycolor.color import spectrum_to_xyz
from skycolor.constants import WL_COARSE
from skycolor.spectra import solar_irradiance

SUN_NODES = np.array([-6,-5.5,-5,-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-.5,0,.5,1,1.5,
                      2,3,4,5.5,7,9.5,12,16,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90.])
AOD_NODES = np.array([0,.00625,.0125,.025,.05,.1,.15,.225,.3])


def axes(dense=False, cap_dense=False, compact=False):
    psi = np.unique(np.r_[0.,np.geomspace(.05,5.,25),
                         np.arange(5.25,12.001,.25) if cap_dense else [6.,8.,10.,12.]])
    chi = np.arange(0.,361.,6.)
    z = np.unique(np.r_[np.arange(0.,76.,3.),np.arange(76.,85.,1.),
                        np.arange(85.,88.,.125 if dense else .25),
                        np.arange(88.,90.001,.0625 if dense else .125)])
    mu = np.sort(np.cos(np.radians(z))); mu[0]=0.; mu[-1]=1.
    az = (np.r_[np.arange(0.,180.,8.),180.] if compact else
          np.unique(np.r_[np.arange(0.,181.,4.),np.geomspace(.05,5.,17)]))
    return mu,az,psi,chi


def cap_cosine(height,psi,chi):
    p,c = np.meshgrid(np.radians(psi),np.radians(chi),indexing='ij')
    return np.cos(p)*np.sin(np.radians(height))+np.sin(p)*np.cos(c)*np.cos(np.radians(height))


def view_grid(height,dense=False,cap_dense=False,compact=False):
    mu,az,psi,chi = axes(dense,cap_dense,compact)
    cm = cap_cosine(height,psi,chi); valid=cm>=0
    p,c = np.meshgrid(np.radians(psi),np.radians(chi),indexing='ij'); h=np.radians(height)
    xx = np.cos(p)*np.cos(h)-np.sin(p)*np.cos(c)*np.sin(h)
    yy = np.sin(p)*np.sin(c)
    zz,aa = np.meshgrid(np.degrees(np.arccos(mu)),az,indexing='ij')
    z = np.r_[np.degrees(np.arccos(np.clip(cm[valid],0,1))),zz.ravel()]
    a = np.r_[np.degrees(np.arctan2(yy[valid],xx[valid]))%360,aa.ravel()]
    return z,a,valid


def unique_rays(z,a):
    """Reuse the same azimuth-reflection symmetry already used by the world grid.

    Sea-level horizontally uniform clear atmospheres and sun azimuth zero only.
    Keys round angles to 1e-10 degrees to identify floating-point representations
    of identical mirror rays. The actual solve uses an original, unrounded ray.
    Reference generation does NOT use this reduction.
    """
    folded = np.minimum(a%360,360-a%360)
    folded=np.where(z==0,0,folded)  # Azimuth is undefined at the zenith.
    _,indices,inverse = np.unique(np.round(np.c_[z,folded],10),axis=0,
                                 return_index=True,return_inverse=True)
    return z[indices],folded[indices],indices,inverse


def colour_weights(stride=2):
    """Cubic solar-normalized transfer integrated on the original 81 CIE nodes."""
    wl = WL_COARSE[::stride]
    basis = CubicSpline(wl,np.eye(len(wl)),axis=0)(WL_COARSE).T
    weights = spectrum_to_xyz(basis*solar_irradiance(WL_COARSE),WL_COARSE)
    return weights/solar_irradiance(wl)[:,None]


def split(xyz,valid,dense=False,cap_dense=False,compact=False):
    mu,az,psi,chi = axes(dense,cap_dense,compact)
    n = int(valid.sum()); cap=np.zeros((*valid.shape,3)); cap[valid]=xyz[:n]
    return xyz[n:].reshape(len(mu),len(az),3),cap


def encode(world,cap):
    vals = np.r_[world.reshape(-1,3),cap.reshape(-1,3)]
    if not np.isfinite(vals).all() or (vals<0).any():
        raise ValueError('Non-finite/negative XYZ')
    logs = np.log2(np.maximum(vals,1e-30))
    lo = np.array([logs[vals[:,i]>0,i].min() for i in range(3)])
    step = np.maximum(logs.max(axis=0)-lo,1e-12)/254
    q = np.clip(1+np.rint((logs-lo)/step),1,255).astype('u1'); q[vals==0]=0
    return np.r_[lo,step].astype('<f4').tobytes()+zlib.compress(q.tobytes(),9)


def decode(blob,dense=False,cap_dense=False,compact=False):
    mu,az,psi,chi = axes(dense,cap_dense,compact); nw=len(mu)*len(az)
    if len(blob)<25: raise ValueError('Truncated asset')
    header = np.frombuffer(blob[:24],'<f4').astype(float)
    if not np.isfinite(header).all() or (header[3:]<=0).any():
        raise ValueError('Invalid log header')
    raw = zlib.decompress(blob[24:])
    if len(raw)!=(nw+len(psi)*len(chi))*3: raise ValueError('Invalid decoded length')
    q = np.frombuffer(raw,'u1').reshape(-1,3)
    vals = np.where(q==0,0,np.exp2(header[:3]+(q.astype(float)-1)*header[3:]))
    if not np.isfinite(vals).all(): raise ValueError('Non-finite decoded XYZ')
    return vals[:nw].reshape(len(mu),len(az),3),vals[nw:].reshape(len(psi),len(chi),3)


def sample(world,cap,directions,endpoint_h,target_h=None,dense=False,cap_dense=False,compact=False):
    """CPU diagnostic consumer, independent of the GLSL implementation."""
    mu,az,psi,chi = axes(dense,cap_dense,compact)
    d = np.asarray(directions)
    w = RegularGridInterpolator((mu,az),world)(np.c_[np.clip(d[:,2],0,1),
        np.abs(np.degrees(np.arctan2(d[:,1],d[:,0])))])
    h = np.radians(endpoint_h if target_h is None else target_h)
    s = np.array([np.cos(h),0,np.sin(h)]); e=np.array([-np.sin(h),0,np.cos(h)])
    pe = d@e; ps=d@s
    p = np.degrees(np.arctan2(np.hypot(pe,d[:,1]),ps))
    c = np.degrees(np.arctan2(d[:,1],pe))%360
    mask = p<12
    if not mask.any(): return w
    pp,cc = p[mask],c[mask]
    ip = np.clip(np.searchsorted(psi,pp,side='right')-1,0,len(psi)-2)
    ic = np.clip(np.searchsorted(chi,cc,side='right')-1,0,len(chi)-2)
    cm = cap_cosine(endpoint_h,psi,chi)
    def smooth(x):
        x=np.clip(x,0,1); return x*x*(3-2*x)
    fp=(pp-psi[ip])/(psi[ip+1]-psi[ip]); fc=(cc-chi[ic])/(chi[ic+1]-chi[ic])
    coverage=np.zeros(len(pp)); weighted=np.zeros((len(pp),3))
    # Corner confidence is interpolated with the same basis as radiance. Using
    # cell-min visibility would jump when the enclosing cell changes.
    for dp,dc,basis in [(0,0,(1-fp)*(1-fc)),(1,0,fp*(1-fc)),
                        (0,1,(1-fp)*fc),(1,1,fp*fc)]:
        weight=basis*smooth(cm[ip+dp,ic+dc]/np.sin(np.radians(.05)))
        coverage+=weight; weighted+=weight[:,None]*cap[ip+dp,ic+dc]
    v=weighted/np.maximum(coverage[:,None],1e-30)
    blend = smooth((12-pp)/4)*smooth(coverage)
    w[mask] = (1-blend[:,None])*w[mask]+blend[:,None]*v
    return w
