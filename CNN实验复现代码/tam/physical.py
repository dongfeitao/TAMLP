from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy import signal
from scipy.io import loadmat

from .common import write_csv, save_json
from .data import read_raw, normalize, representations, fit_normalizer
from .manifest import splits, validated


def spectrum(x,fs):
    x=np.asarray(x,dtype=np.float64);x=x-x.mean()
    w=signal.windows.hann(len(x),sym=False)
    return np.fft.rfftfreq(len(x),1/fs),2*np.abs(np.fft.rfft(x*w))/w.sum()


def envelope_spectrum(x,fs):
    sos=signal.butter(4,[1000,4500],fs=fs,btype='bandpass',output='sos')
    return spectrum(np.abs(signal.hilbert(signal.sosfiltfilt(sos,x))),fs)


def select_peak(f,a,center,width):
    band=np.abs(f-center)<=width
    sides=(np.abs(f-center)>width)&(np.abs(f-center)<=width+8)
    floor=np.median(a[sides]);indices,_=signal.find_peaks(a,prominence=3*floor)
    candidates=indices[band[indices]]
    peak=int(candidates[np.argmax(a[candidates])]) if len(candidates) else None
    return float(a[band].max()),None if peak is None else float(f[peak]),None if peak is None else float(a[peak])


def self_spectra(cfg,include_inputs=False,outer=1):
    out=cfg['output']/'self_spectra';out.mkdir(parents=True,exist_ok=True)
    fs=cfg['sample_rate'];speed=cfg['target_speed'];brake=cfg['target_brake'];shaft=speed/60
    bpfo=8*shaft/2*(1-5.953/25);bpfi=8*shaft/2*(1+5.953/25)
    selected=[];table=[]
    fig,axes=plt.subplots(3,2,figsize=(11,8),layout='constrained')
    for i,(label,center) in enumerate((('healthy',shaft),('outer',bpfo),('inner',bpfi))):
        files=sorted((cfg['self_root']/label/f'{speed}-{brake}').glob('*.csv'))
        if not files:raise FileNotFoundError(label)
        path=files[(len(files)-1)//2]
        x=read_raw(path,cfg);selected.append((label,path,x))
        f,a=spectrum(x[:,0],fs);ef,ea=envelope_spectrum(x[:,0],fs)
        _,peak,amp=select_peak(ef,ea,center,4)
        table.append({'class':label,'path':str(path.relative_to(cfg['self_root'])),'nominal_hz':center,'measured_peak_hz':peak,'peak_amplitude':amp})
        for j,(ff,aa) in enumerate(((f,a),(ef,ea))):
            ax=axes[i,j];ax.plot(ff,aa,color='#244D70',lw=.95);ax.set_xlim(0,400);ax.set_xlabel('Frequency (Hz)');ax.set_ylabel(label+'\nAmplitude (recorded units)')
            ax.axvline(shaft,color='#777777',ls=':',lw=1)
            if j==1 and label!='healthy':ax.axvline(center,color='#C75637' if label=='outer' else '#26917C',ls='--',lw=1.2)
            if j==1 and peak is not None:
                ax.scatter(peak,amp,c='#C75637' if label=='outer' else '#26917C' if label=='inner' else '#777777',s=20)
                ax.set_title(f'Measured peak: {peak:g} Hz')
        if i==0:axes[0,0].set_title('Raw vibration spectrum')
    legend=fig.legend(handles=[Line2D([0],[0],c='#777777',ls=':',label=f'Shaft {shaft:g} Hz'),
                        Line2D([0],[0],c='#C75637',ls='--',label=f'BPFO {bpfo:.2f} Hz'),
                        Line2D([0],[0],c='#26917C',ls='--',label=f'BPFI {bpfi:.2f} Hz')],loc='upper center',bbox_to_anchor=(.5,1.04),ncol=3,frameon=False)
    fig.savefig(out/'Figure5.png',dpi=300,bbox_inches='tight',bbox_extra_artists=[legend]);plt.close(fig)
    write_csv(out/'Figure5_peaks.csv',table)
    if not include_inputs:return
    rows=validated(cfg);_,dev,_=splits(rows,outer,cfg)
    stats=fit_normalizer(dev,cfg);save_json(out/'normalization.json',stats)
    fig,axes=plt.subplots(3,4,figsize=(12,7),layout='constrained')
    start=5*cfg['window'];end=start+cfg['window']
    for i,(label,path,x) in enumerate(selected):
        window=normalize(x[start:end],stats);t,f,tf=representations(window,cfg)
        axes[i,0].plot(np.arange(cfg['window'])/fs*1000,x[start:end,0],color='#244D70',lw=.7)
        axes[i,0].set_xlabel('Time within window (ms)');axes[i,0].set_ylabel(label+'\nRecorded units')
        for j,image in enumerate((np.tile(t[0],(128,1)),np.tile(f[0],(128,1)),tf),1):
            axes[i,j].imshow(image,cmap='gray',vmin=0,vmax=255,aspect='auto');axes[i,j].axis('off')
    for ax,title in zip(axes[0],('Window waveform','Time grayscale','Log spectrum','Morlet CWT')):ax.set_title(title)
    fig.savefig(out/'FigureS2.png',dpi=300);plt.close(fig)


def screen_record(data,source,cfg,fs,n,file):
    x=np.asarray(source['Data'],dtype=np.float64)
    axis=data['X'][int(source['XIndex'])-1]
    times=np.asarray(axis['Data'],dtype=np.float64)
    if (x.ndim!=1 or len(x)<n or not np.isfinite(x).all() or
        times.shape!=x.shape or not np.isfinite(times).all() or
        not np.all(np.diff(times)>0) or axis['Raster']!=source['Raster']):
        raise ValueError(f'Invalid vibration trace or timestamps: {file}')
    duration=float(times[-1]-times[0])
    measured=float(1/np.median(np.diff(times)))
    if abs(measured/fs-1)>cfg['fs_tolerance_fraction'] or abs(duration-4)>cfg['duration_tolerance_s']:
        raise ValueError(f'Unexpected time axis: {file}, {measured} Hz, {duration} s')
    value=source.get('Unit')
    unit='' if value is None or not np.size(value) else str(value).strip()
    if cfg['expected_unit'] and unit!=cfg['expected_unit']:
        raise ValueError(f'Unexpected or missing vibration unit: {file}')
    return x[:n],dict(stored_points=len(x),duration_s=duration,median_rate_hz=measured,mean_rate_hz=(len(x)-1)/duration,
                       nominal_hz=fs,unit=unit or 'unknown',unit_present=bool(unit))

def paderborn(cfg):
    root=cfg['paderborn_root'];out=cfg['output']/'paderborn';out.mkdir(parents=True,exist_ok=True)
    ids=['K001','K002','K003','K004','K005','K006','KA01','KA03','KA04','KA05']
    fs=64000;n=249600;bpfo=8*25/2*(1-6.75/28.55)
    table=[];records=[];spectra={};summary={}
    for bearing in ids:
        summary[bearing]={}
        for force,code in ((400,'F04'),(1000,'F10')):
            files=sorted((root/bearing).rglob(f'N15_M07_{code}_{bearing}_*.mat'))
            if len(files)!=20:raise ValueError(f'{bearing} {force} N: expected 20 files, got {len(files)}')
            group=[];sp=[]
            for file in files:
                data=loadmat(file,simplify_cells=True)[file.stem]
                source=next(y for y in data['Y'] if y['Name']=='vibration_1')
                x,audit=screen_record(data,source,cfg,fs,n,file)
                x=signal.detrend(x[:n],type='linear');rms=float(np.sqrt(np.mean(x*x)))
                f,s=envelope_spectrum(x,fs);mask=f<=400;f=f[mask];s=s[mask];sp.append(s)
                row={'bearing':bearing,'force_N':force,'file':file.name,'rms':rms,**audit}
                for h in (1,2,3):
                    band,peak,amp=select_peak(f,s,h*bpfo,2*h)
                    row.update({f'h{h}_band':band,f'h{h}_peak_hz':peak,f'h{h}_peak_amplitude':amp})
                group.append(row);records.append(row)
            spectra[bearing,force]=np.median(sp,axis=0)
            summary[bearing][force]={'rms':float(np.median([r['rms'] for r in group])),
                                     'band':float(np.median([r['h1_band'] for r in group])),
                                     'count':sum(r['h1_peak_hz'] is not None for r in group),'records':len(group)}
        a,b=summary[bearing][400],summary[bearing][1000]
        table.append({'bearing':bearing,'damage_type':{'KA01':'EDM','KA03':'Engraved','KA04':'Fatigue pitting','KA05':'Engraved'}.get(bearing,'Healthy'),
                      'records_400':a['records'],'records_1000':b['records'],'RMS_400':a['rms'],'RMS_1000':b['rms'],
                      'BPFO_band_400':a['band'],'BPFO_band_1000':b['band'],'peak_count_400':a['count'],'peak_count_1000':b['count'],
                      'RMS_change_percent':100*(b['rms']/a['rms']-1),'BPFO_change_percent':100*(b['band']/a['band']-1)})
        print(f'{bearing}: 40 records complete',flush=True)
    if len({r['unit'] for r in records})!=1:raise ValueError('Inconsistent vibration units across records')
    write_csv(out/'Table10.csv',[{'condition':'N15_M07_F04','speed_rpm':1500,'torque_Nm':.7,'radial_force_N':400},
                                 {'condition':'N15_M07_F10','speed_rpm':1500,'torque_Nm':.7,'radial_force_N':1000}])
    write_csv(out/'Table11.csv',table);write_csv(out/'record_metrics.csv',records);save_json(out/'settings.json',{'fs':fs,'samples':n,'bpfo_hz':bpfo,'specimens':ids,'radial_forces':[400,1000],'speed_rpm':1500,'torque_Nm':.7})
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax,bearing,title in [(axs[0,0],'K001','(a) Healthy K001'),(axs[0,1],'KA01','(b) Outer-race defect KA01')]:
        for force,color in ((400,'#237C9D'),(1000,'#C44E35')):ax.plot(f,spectra[bearing,force],color=color,label=f'{force} N')
        ax.axvline(25,c='#999999',ls=':',lw=.8);ax.text(25,1.01,'1×',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        for h in (1,2,3):
            ax.axvline(h*bpfo,c='#666666',ls='--',lw=.8);ax.text(h*bpfo,1.01,'BPFO' if h==1 else f'{h}×',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        ax.set_xlim(0,260);ax.set_xlabel('Frequency (Hz)');ax.set_ylabel('Envelope amplitude (recorded units)');ax.set_title(title,pad=16);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False)
    for ax,metric,title in [(axs[1,0],'rms','(c) Paired RMS'),(axs[1,1],'band','(d) Paired BPFO-band amplitude')]:
        for bearing in ids:
            defect=bearing.startswith('KA');color='#B34C3B' if defect else '#397B96';marker='s' if defect else 'o'
            ax.plot([400,1000],[summary[bearing][force][metric] for force in (400,1000)],c=color,marker=marker,lw=1)
        ax.set_xticks([400,1000]);ax.set_xlabel('Radial force (N)');ax.set_ylabel('Amplitude (recorded units)');ax.set_title(title)
        ax.legend(handles=[Line2D([0],[0],c='#397B96',marker='o',label='Healthy'),Line2D([0],[0],c='#B34C3B',marker='s',label='Outer-race defect')],loc='upper center',bbox_to_anchor=(.5,-.23),ncol=2,frameon=False)
    fig.savefig(out/'Figure6.png',dpi=300);plt.close(fig)
