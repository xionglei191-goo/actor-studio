"""Causal audio frames shared by training and streaming inference."""
from functools import lru_cache
import numpy as np

FPS=30
N_MELS=64
AUDIO_DIM=N_MELS+3


@lru_cache(maxsize=8)
def filters(rate):
    size=round(rate*.040); fft=1<<(size-1).bit_length()
    hz=np.arange(fft//2+1)*rate/fft
    mel=lambda f:2595*np.log10(1+f/700)
    edges=700*(10**(np.linspace(mel(40),mel(min(7600,rate/2)),N_MELS+2)/2595)-1)
    banks=np.maximum(0,np.minimum((hz[:,None]-edges[:-2])/(edges[1:-1]-edges[:-2]),
                                  (edges[2:]-hz[:,None])/(edges[2:]-edges[1:-1])))
    banks/=np.maximum(1,banks.sum(axis=0))
    return np.hanning(size).astype('f'),fft,banks.astype('f')


class AudioFrames:
    def __init__(self,rate):
        self.rate=rate;self.window,self.fft,self.banks=filters(rate)
        self.buffer=np.zeros(0,'f');self.offset=0;self.frame=0

    def push(self,pcm):
        self.buffer=np.concatenate([self.buffer,np.asarray(pcm,dtype='f').reshape(-1)])
        limit=len(self.buffer)+self.offset
        end_frame=((limit+1)*FPS-1)//self.rate
        if end_frame<=self.frame:return np.empty((0,AUDIO_DIM),'f')
        ends=np.arange(self.frame+1,end_frame+1)*self.rate//FPS-self.offset
        indices=ends[:,None]+np.arange(-len(self.window),0)[None,:]
        samples=self.buffer[indices.clip(0,len(self.buffer)-1)]*(indices>=0)
        rms=np.sqrt(np.mean(samples*samples,axis=1)+1e-10)
        spec=np.abs(np.fft.rfft(samples*self.window,n=self.fft))**2
        # Fix the bin reduction order across packet sizes. BLAS can otherwise
        # pick a different accumulation kernel when future samples are appended.
        band_energy = np.einsum('tf,fb->tb', spec, self.banks, optimize=False)
        mel=np.log(np.maximum(band_energy/(len(self.window)**2),1e-11))
        # Autocorrelation supplies a voicing confidence and the lag with most pitch energy.
        ac=np.fft.irfft(spec,n=self.fft)
        lag0=max(1,int(self.rate/460));lag1=min(self.fft//2,int(self.rate/65))
        lag=lag0+ac[:,lag0:lag1].argmax(axis=1)
        confidence=(ac[np.arange(len(ac)),lag]/np.maximum(ac[:,0],1e-8)).clip(0,1)
        pitch=np.where(confidence>.22,np.log2(self.rate/lag/180),0)
        self.frame=int(end_frame)
        keep=max(0,int(ends[-1])-len(self.window))
        self.buffer=self.buffer[keep:];self.offset+=keep
        return np.column_stack([(mel+18)/5,np.log10(rms)+2,pitch,confidence]).astype('f')


def offline(pcm,rate):
    stream=AudioFrames(rate)
    chunks=[stream.push(pcm[i:i+rate*2]) for i in range(0,len(pcm),rate*2)]
    return np.concatenate(chunks) if chunks else np.empty((0,AUDIO_DIM),'f')
