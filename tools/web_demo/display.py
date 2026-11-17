"""Display-only CPU audit, constrained against skycolor.color by tests."""
import numpy as np
from skycolor.color import tonemap_aces, srgb_encode, xyz_to_linear_srgb


def display(xyz, exposure):
    xyz = np.asarray(xyz)
    rgb = xyz_to_linear_srgb(xyz)*exposure
    lum = rgb @ np.array([.2126,.7152,.0722])
    scale = np.where(lum>1e-12,tonemap_aces(lum)/np.maximum(lum,1e-12),0)
    return srgb_encode(rgb*scale[...,None])


def metrics(candidate, reference, directions, exposure):
    delta = np.linalg.norm(candidate-reference,axis=-1)
    relative = delta/np.maximum(np.linalg.norm(reference,axis=-1),1e-30)
    row = dict(xyz_absolute_max=float(delta.max()),xyz_relative_p95=float(np.percentile(relative,95)),
               xyz_relative_max=float(relative.max()),peak_direction=directions[int(relative.argmax())].tolist())
    for ev in (0,4):
        err = np.abs(display(candidate,exposure*2**ev)-display(reference,exposure*2**ev))*255
        peak = int(err.max(axis=-1).argmax())
        row[f'ev{ev}'] = dict(channel_p95=float(np.percentile(err,95)),channel_max=float(err.max()),
                              peak_direction=directions[peak].tolist(),peak_reference_xyz=reference[peak].tolist())
    return row
