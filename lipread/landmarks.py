"""Shared visual landmark sampling and normalization, independent of training."""
import numpy as np


def distinct_frame_indices(times, count=48, duration=2):
    """Same minimum-error chronological sampling as the frozen rich data."""
    times=np.asarray(times,dtype=float)
    if len(times)<count or np.any(np.diff(times)<=0):
        raise ValueError('Need enough distinct chronological source frames')
    target=np.arange(count)*(duration/count)
    errors=(target[:,None]-times[None,:])**2;n=len(times)
    cost=np.full((count,n),np.inf);parents=np.full((count,n),-1,int);cost[0]=errors[0]
    for i in range(1,count):
        best=np.inf;at=-1
        for j in range(n):
            if j and cost[i-1,j-1]<best:best=cost[i-1,j-1];at=j-1
            cost[i,j]=best+errors[i,j];parents[i,j]=at
    j=int(cost[-1].argmin());indices=[j]
    for i in range(count-1,0,-1):j=int(parents[i,j]);indices.append(j)
    return np.array(indices[::-1])


def aligned_landmarks(points):
    p=np.asarray(points,dtype=np.float32)
    # Mouth corners are landmarks 48 and 54 (indices 0 and 6 here).
    axis=p[:,6]-p[:,0];width=np.linalg.norm(axis,axis=1)
    if np.any(width<2):raise ValueError('Mouth corners too close')
    center=(p[:,6]+p[:,0])/2;unit=axis/width[:,None]
    delta=p-center[:,None,:]
    aligned=np.stack([(delta*unit[:,None,:]).sum(-1),
        (delta*np.stack([-unit[:,1],unit[:,0]],axis=1)[:,None,:]).sum(-1)],axis=-1)
    aligned/=np.median(width)
    return aligned
