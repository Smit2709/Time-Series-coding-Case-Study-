"""Day-ahead household power forecasting. Run with --quick only for smoke testing."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, itertools, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings('ignore')
TARGET='Global_active_power'
COV=['Global_reactive_power','Voltage','Global_intensity']
H=24

def load_data(path, out):
    raw=pd.read_csv(path,sep=';',na_values='?',dtype={c:'float32' for c in [TARGET,*COV,'Sub_metering_1','Sub_metering_2','Sub_metering_3']})
    idx=pd.to_datetime(raw.pop('Date')+' '+raw.pop('Time'),format='%d/%m/%Y %H:%M:%S')
    raw.index=idx
    info={'minute_rows':len(raw),'missing_by_column':raw.isna().sum().to_dict(),'duplicate_timestamps':int(idx.duplicated().sum()),'first':str(idx.min()),'last':str(idx.max())}
    raw=raw.groupby(level=0).mean().sort_index()
    hourly=raw.resample('h').mean(); counts=raw[TARGET].resample('h').count()
    # Remove incomplete boundary hours; flag hours with fewer than 45 readings.
    hourly=hourly.iloc[1:-1]; counts=counts.reindex(hourly.index)
    hourly.loc[counts<45,:]=np.nan
    info.update(hourly_rows=len(hourly),missing_hourly_target=int(hourly[TARGET].isna().sum()),test_start=str(hourly.index[-336]),test_end=str(hourly.index[-1]))
    (out/'data_summary.json').write_text(json.dumps(info,indent=2))
    hourly.to_csv(out/'hourly_observed.csv'); return hourly

def fill_history(frame):
    # Past-only fill: previous day's reading where available, otherwise last observation.
    x=frame.copy(); x=x.fillna(x.shift(24)).ffill(); return x

def savefig(out,name):
    plt.tight_layout(); plt.savefig(out/name,dpi=140,bbox_inches='tight'); plt.close('all')

def diagnostics(train,out):
    y=train[TARGET].dropna(); fig,ax=plt.subplots(3,1,figsize=(10,8)); y.resample('D').mean().plot(ax=ax[0],title='Daily mean power (training only)'); y.tail(168).plot(ax=ax[1],title='Final training week'); y.groupby(y.index.hour).mean().plot(ax=ax[2],title='Mean by hour of day');
    for a in ax:a.set_ylabel('kW')
    savefig(out,'01_eda.png')
    z=y.tail(24*90); st=STL(z,period=24,robust=True).fit(); st.plot(); savefig(out,'02_stl.png')
    rows=[]; fig,axes=plt.subplots(3,2,figsize=(11,8))
    for i,(label,s) in enumerate([('level',z),('first_difference',z.diff().dropna()),('daily_difference',z.diff(24).dropna())]):
        a=adfuller(s,autolag='AIC'); k=kpss(s,regression='c',nlags='auto'); rows.append({'series':label,'ADF_stat':a[0],'ADF_p':a[1],'KPSS_stat':k[0],'KPSS_p':k[1]}); plot_acf(s,lags=168,ax=axes[i,0],title=label+' ACF'); plot_pacf(s,lags=48,ax=axes[i,1],method='ywm',title=label+' PACF')
    savefig(out,'03_stationarity.png'); pd.DataFrame(rows).to_csv(out/'stationarity.csv',index=False)
    train.corr().to_csv(out/'correlations.csv')

def benchmarks(y):
    return {'Mean':np.repeat(y.mean(),H),'Naive':np.repeat(y.iloc[-1],H),'Daily seasonal naive':y.iloc[-24:].to_numpy(),'Weekly seasonal naive':y.iloc[-168:-144].to_numpy(),'Drift':y.iloc[-1]+np.arange(1,H+1)*(y.iloc[-1]-y.iloc[0])/(len(y)-1)}

def fit_sar(y,order,seasonal,exog=None,maxiter=40):
    return SARIMAX(y,exog=exog,order=order,seasonal_order=seasonal,enforce_stationarity=False,enforce_invertibility=False,loglikelihood_burn=60).fit(disp=False,maxiter=maxiter)

def grid_search(y,out,quick):
    # Equal length and fixed seasonal specification for all 147 nonseasonal orders.
    # A short recent training window keeps the mandated exhaustive search tractable.
    y=y.tail(24*21); rows=[]
    orders=list(itertools.product(range(7),range(3),range(7)))
    if quick: orders=[(0,0,0),(1,0,0),(1,0,1),(1,1,0)]
    for order in orders:
        try:
            m=fit_sar(y,order,(0,1,0,24),maxiter=35); rows.append({'p':order[0],'d':order[1],'q':order[2],'AIC':m.aic,'converged':bool(m.mle_retvals['converged'])})
        except Exception as e: rows.append({'p':order[0],'d':order[1],'q':order[2],'AIC':np.nan,'converged':False,'error':str(e)})
    grid=pd.DataFrame(rows); grid.to_csv(out/'sarima_grid.csv',index=False); valid=grid[grid.converged & np.isfinite(grid.AIC)]
    if valid.empty: raise RuntimeError('No converged grid models')
    best=valid.sort_values('AIC').iloc[0]; order=tuple(int(best[c]) for c in ['p','d','q']); rows=[]
    for seasonal in [(0,1,0,24),(1,0,0,24),(0,0,1,24),(0,1,1,24),(1,1,0,24),(0,0,0,24)]:
        try:
            m=fit_sar(y,order,seasonal); rows.append({'seasonal':seasonal,'AIC':m.aic,'converged':bool(m.mle_retvals['converged'])})
        except Exception: pass
    s=pd.DataFrame(rows); s.to_csv(out/'seasonal_grid.csv',index=False); s=s[s.converged & np.isfinite(s.AIC)]; seasonal=tuple(s.sort_values('AIC').iloc[0].seasonal) if len(s) else (0,1,0,24)
    return order,seasonal

def features(frame):
    # Every lag is >=24 so all values are known before a day-ahead block starts.
    y=frame[TARGET]; x=pd.DataFrame(index=frame.index)
    for lag in [24,25,48,72,168]: x[f'lag_{lag}']=y.shift(lag)
    for w in [24,72,168]:
        x[f'roll_mean_{w}']=y.shift(24).rolling(w).mean(); x[f'roll_std_{w}']=y.shift(24).rolling(w).std()
    for c in COV:
        x[c+'_lag24']=frame[c].shift(24); x[c+'_mean24']=frame[c].shift(24).rolling(24).mean()
    x['hour_sin']=np.sin(2*np.pi*x.index.hour/24); x['hour_cos']=np.cos(2*np.pi*x.index.hour/24); x['dow_sin']=np.sin(2*np.pi*x.index.dayofweek/7); x['dow_cos']=np.cos(2*np.pi*x.index.dayofweek/7); x['weekend']=(x.index.dayofweek>=5).astype(int); x['month']=x.index.month
    return x

def exogenous(frame):
    x=features(frame); return x[['hour_sin','hour_cos','dow_sin','dow_cos']+[c+'_lag24' for c in COV]]

def train_ml(train):
    x=features(train); y=train[TARGET]; valid=x.notna().all(axis=1)&y.notna(); x=x.loc[valid]; y=y.loc[valid]; groups={'HGB lags':['lag_24','lag_25','lag_48','lag_72','lag_168'],'HGB lags + rolling':[c for c in x if c.startswith(('lag_','roll_'))],'HGB + calendar':[c for c in x if not c.startswith(tuple(COV))],'HGB all':list(x.columns)}
    return {name:(HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,random_state=42).fit(x[cols],y),cols) for name,cols in groups.items()}

def chronos_load():
    import torch
    from chronos import BaseChronosPipeline
    torch.manual_seed(42); return BaseChronosPipeline.from_pretrained('amazon/chronos-t5-small',device_map='cuda' if torch.cuda.is_available() else 'cpu',torch_dtype=torch.float32)

def chronos_predict(model,y):
    import torch
    samples=model.predict(torch.tensor(y.tail(512).to_numpy(),dtype=torch.float32),prediction_length=24).cpu().numpy()[0]; return np.mean(samples,axis=0),np.quantile(samples,.025,axis=0),np.quantile(samples,.975,axis=0)

def predict_day(history,index,models,order,seasonal,foundation,sar_params=None):
    y=history[TARGET]; preds=benchmarks(y); intervals={}; future=pd.DataFrame(index=index,columns=history.columns,dtype=float); combined=pd.concat([history,future]); x=features(combined).loc[index]
    for name,(m,cols) in models.items(): preds[name]=m.predict(x[cols])
    recent=history.tail(24*30); ex=exogenous(combined); extrain=ex.loc[recent.index]; exfuture=ex.loc[index]
    for name,xt,xf in [('SARIMA',None,None),('SARIMAX',extrain,exfuture)]:
        m=(fit_sar(recent[TARGET],order,seasonal,xt) if sar_params is None else SARIMAX(recent[TARGET],exog=xt,order=order,seasonal_order=seasonal,enforce_stationarity=False,enforce_invertibility=False,loglikelihood_burn=60).filter(sar_params[name])); fc=m.get_forecast(H,exog=xf); preds[name]=np.asarray(fc.predicted_mean); intervals[name]=np.asarray(fc.conf_int());
    if foundation is not None:
        p,l,u=chronos_predict(foundation,y); preds['Chronos']=p; intervals['Chronos']=np.column_stack([l,u])
    return preds,intervals

def evaluate(pred, out):
    actual=pred['Actual']; rows=[]
    for c in pred:
        if c=='Actual' or c.endswith(('_lower','_upper')):continue
        err=(pred[c]-actual).dropna(); rows.append({'model':c,'RMSE':np.sqrt((err**2).mean()),'MAE':err.abs().mean(),'bias':err.mean(),'n':len(err)})
    scores=pd.DataFrame(rows).sort_values('RMSE'); bench=scores[scores.model.isin(benchmarks(pd.Series(np.ones(168))).keys())].RMSE.min(); scores['RMSE_skill_percent']=100*(1-scores.RMSE/bench); scores.to_csv(out/'metrics.csv',index=False)
    coverage=[]
    for c in pred:
        if c.endswith('_lower'):
            name=c[:-6]; valid=actual.notna() & pred[c].notna() & pred[name+'_upper'].notna(); coverage.append({'model':name,'coverage':((actual[valid]>=pred[c][valid]) & (actual[valid]<=pred[name+'_upper'][valid])).mean(),'mean_interval_width':(pred[name+'_upper'][valid]-pred[c][valid]).mean()})
    if coverage: pd.DataFrame(coverage).to_csv(out/'interval_coverage.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5)); scores.set_index('model').RMSE.sort_values().plot.barh(ax=ax); ax.set_xlabel('RMSE (kW)'); savefig(out,'06_metrics.png')
    cols=[c for c in pred if c!='Actual' and not c.endswith(('_lower','_upper'))]; fig,axes=plt.subplots(len(cols),1,figsize=(12,2.2*len(cols)),sharex=True)
    for c,a in zip(cols,axes): pred[['Actual',c]].plot(ax=a); a.set_ylabel('kW'); a.set_title(c)
    savefig(out,'05_test_forecasts.png')
    fig,ax=plt.subplots(figsize=(10,5)); (pred[cols].subtract(actual,axis=0)).boxplot(ax=ax,rot=60); ax.set_ylabel('Forecast error (kW)'); savefig(out,'07_errors.png'); return scores

def main(path,out,quick=False,skip_chronos=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); hourly=load_data(path,out); train=fill_history(hourly.iloc[:-336]); test=hourly.iloc[-336:]; diagnostics(train,out); models=train_ml(train); order,seasonal=grid_search(train[TARGET],out,quick)
    (out/'settings.json').write_text(json.dumps({'order':order,'seasonal':seasonal,'quick':quick,'chronos_skipped':skip_chronos,'test_hours':336},indent=2))
    foundation=None if skip_chronos else chronos_load(); allpred=[]
    # Fit statistical coefficients before testing; update states from available history each day.
    recent=train.tail(720); sar_params={'SARIMA':fit_sar(recent[TARGET],order,seasonal).params,'SARIMAX':fit_sar(recent[TARGET],order,seasonal,exogenous(train).loc[recent.index]).params}
    for start in range(0,len(test),24):
        idx=test.index[start:start+24]; history=fill_history(hourly.loc[hourly.index<idx[0]]); p,intervals=predict_day(history,idx,models,order,seasonal,foundation,sar_params); block=pd.DataFrame(p,index=idx); block['Actual']=test.loc[idx,TARGET]
        for name,v in intervals.items(): block[name+'_lower']=v[:,0]; block[name+'_upper']=v[:,1]
        allpred.append(block)
    pred=pd.concat(allpred); pred.to_csv(out/'test_predictions.csv'); print(evaluate(pred,out).to_string(index=False))
    # Residual diagnostics from pre-test data only.
    m=fit_sar(train[TARGET].tail(720),order,seasonal); r=m.resid.iloc[max(48,m.loglikelihood_burn):]; fig,ax=plt.subplots(1,2,figsize=(10,4)); plot_acf(r,lags=48,ax=ax[0]); ax[1].hist(r,bins=30); ax[1].set_title('SARIMA residual distribution'); savefig(out,'04_residuals.png'); acorr_ljungbox(r,lags=[24,48],return_df=True).to_csv(out/'ljung_box.csv')
    hist=fill_history(hourly); idx=pd.date_range(hourly.index[-1]+pd.Timedelta(hours=1),periods=24,freq='h'); future,intervals=predict_day(hist,idx,train_ml(hist),order,seasonal,foundation); f=pd.DataFrame(future,index=idx)
    for name,v in intervals.items(): f[name+'_lower']=v[:,0]; f[name+'_upper']=v[:,1]
    f.to_csv(out/'future_24h.csv'); fig,ax=plt.subplots(figsize=(12,6)); hist[TARGET].tail(48).plot(ax=ax,label='Observed'); f[list(future)].plot(ax=ax); ax.fill_between(idx,f['SARIMAX_lower'].to_numpy(),f['SARIMAX_upper'].to_numpy(),alpha=.15,label='SARIMAX 95% interval'); ax.set_ylabel('kW'); ax.legend(fontsize=7,ncol=2); savefig(out,'08_future.png')



import os
os.environ['OMP_NUM_THREADS']='1'; os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,time
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

def run(source='outputs',destination='improved_outputs'):
    src=Path(source); out=Path(destination); out.mkdir(exist_ok=True,parents=True)
    p=pd.read_csv(src/'test_predictions.csv',index_col=0,parse_dates=True)
    y=pd.read_csv(src/'hourly_observed.csv',index_col=0,parse_dates=True).Global_active_power
    filled=y.fillna(y.shift(24)).ffill(); train=filled.loc[filled.index<p.index[0]]
    assert len(p)==336 and p.index.equals(y.index[-336:]) and np.allclose(p.Actual,y.loc[p.index])
    names=[c for c in p if c!='Actual' and not c.endswith(('_lower','_upper'))]
    err=p[names].sub(p.Actual,axis=0); days=np.arange(len(p))//24; leads=np.arange(len(p))%24+1
    daily=err.pow(2).groupby(days).mean().pow(.5); daily.index=p.index[::24]; daily.to_csv(out/'daily_rmse.csv')
    horizon=err.pow(2).groupby(leads).mean().pow(.5); horizon.index.name='lead_hour'; horizon.to_csv(out/'horizon_rmse.csv')
    # Paired day-block bootstrap, descriptive only given the short dependent test series.
    rng=np.random.default_rng(42); draws=rng.integers(0,14,(10000,14)); rows=[]
    for a,b in [('HGB all','HGB lags'),('HGB lags','Weekly seasonal naive'),('HGB lags','Chronos')]:
        x=daily[a].to_numpy()**2; z=daily[b].to_numpy()**2; d=np.sqrt(x[draws].mean(axis=1))-np.sqrt(z[draws].mean(axis=1)); rows.append(dict(model=a,reference=b,RMSE_difference=np.sqrt(x.mean())-np.sqrt(z.mean()),lower=np.quantile(d,.025),upper=np.quantile(d,.975),days_won=int((x<z).sum())))
    pd.DataFrame(rows).to_csv(out/'paired_bootstrap.csv',index=False)
    # Separate HGB model, calibrated on 28 days strictly before test; no test-based tuning.
    x=pd.DataFrame({f'lag_{k}':filled.shift(k) for k in [24,25,48,72,168]}); cal_start=p.index[0]-pd.Timedelta(days=28); fit_mask=(x.index<cal_start)&x.notna().all(axis=1)&y.notna(); cal_mask=(x.index>=cal_start)&(x.index<p.index[0])&x.notna().all(axis=1)&y.notna()
    t=time.perf_counter(); h=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1,random_state=42).fit(x.loc[fit_mask],y.loc[fit_mask]); fit_t=time.perf_counter()-t
    residual=np.abs(h.predict(x.loc[cal_mask])-y.loc[cal_mask]); n=len(residual); q=np.sort(residual)[min(n-1,int(np.ceil((n+1)*.95))-1)]; t=time.perf_counter(); pred=h.predict(x.loc[p.index]); inf_t=time.perf_counter()-t; lo=np.maximum(0,pred-q); hi=pred+q; e=pred-p.Actual
    p['Calibrated HGB']=pred; p['Calibrated HGB_lower']=lo; p['Calibrated HGB_upper']=hi
    pd.DataFrame([dict(model='Calibrated HGB lags',RMSE=np.sqrt((e**2).mean()),MAE=e.abs().mean(),calibration_n=n,half_width=q,coverage=((p.Actual>=lo)&(p.Actual<=hi)).mean(),mean_width=(hi-lo).mean(),fit_seconds=fit_t,inference_seconds=inf_t)]).to_csv(out/'calibrated_hgb.csv',index=False)
    # Best converged active seasonal order from original training-only search.
    def sar(s): return SARIMAX(s,order=(2,0,2),seasonal_order=(0,1,1,24),enforce_stationarity=False,enforce_invertibility=False,loglikelihood_burn=60)
    t=time.perf_counter(); m=sar(train.tail(720)).fit(disp=False,maxiter=100); fit_seconds=time.perf_counter()-t; t=time.perf_counter(); seasonal=[]
    for start in p.index[::24]: seasonal.extend(sar(filled.loc[filled.index<start].tail(720)).filter(m.params).forecast(24))
    p['Seasonal sensitivity']=seasonal; se=p['Seasonal sensitivity']-p.Actual
    pd.DataFrame([dict(model='SARIMA (2,0,2)(0,1,1,24)',RMSE=np.sqrt((se**2).mean()),MAE=se.abs().mean(),converged=m.mle_retvals['converged'],fit_seconds=fit_seconds,forecast_seconds=time.perf_counter()-t)]).to_csv(out/'seasonal_sensitivity.csv',index=False)
    p.to_csv(out/'extended_predictions.csv')
    scores=pd.read_csv(src/'metrics.csv'); extra=[]
    for name in ['Seasonal sensitivity','Calibrated HGB']:
        e=p[name]-p.Actual; extra.append(dict(model=name,RMSE=np.sqrt((e**2).mean()),MAE=e.abs().mean(),bias=e.mean(),n=len(e)))
    scores=pd.concat([scores,pd.DataFrame(extra)],ignore_index=True); scores['RMSE_skill_percent']=100*(1-scores.RMSE/scores.loc[scores.model=='Weekly seasonal naive','RMSE'].iloc[0]); scores.sort_values('RMSE').to_csv(out/'extended_metrics.csv',index=False)
    # Additional operational forecast using the same frozen coefficients and newest history.
    idx=pd.date_range(y.index[-1]+pd.Timedelta(hours=1),periods=24,freq='h'); extended=filled.reindex(filled.index.append(idx)); xf=pd.DataFrame({f'lag_{k}':extended.shift(k) for k in [24,25,48,72,168]}).loc[idx]; hp=h.predict(xf); sf=sar(filled.tail(720)).filter(m.params).get_forecast(24)
    f=pd.DataFrame({'Seasonal sensitivity':np.asarray(sf.predicted_mean),'Calibrated HGB':hp,'Calibrated HGB_lower':np.maximum(0,hp-q),'Calibrated HGB_upper':hp+q},index=idx); ci=np.asarray(sf.conf_int()); f['Seasonal sensitivity_lower']=ci[:,0]; f['Seasonal sensitivity_upper']=ci[:,1]; f.to_csv(out/'extended_future_24h.csv')
    fig,ax=plt.subplots(figsize=(9,3.5)); ax.plot(p.index,p.Actual,label='Actual',color='black',lw=.8); ax.plot(p.index,p['Seasonal sensitivity'],label='Active seasonal SARIMA',lw=1); ax.set_ylabel('Power (kW)'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/'seasonal_sensitivity.png',dpi=180); plt.close(fig)
    # Group all original forecasts into three readable four-panel figures.
    for j in range(0,len(names),4):
        fig,axs=plt.subplots(2,2,figsize=(11,6),sharex=True,sharey=True)
        for ax,name in zip(axs.flat,names[j:j+4]):
            ax.plot(p.index,p.Actual,color='black',lw=.8,label='Actual'); ax.plot(p.index,p[name],lw=1,label=name); ax.set_title(name); ax.set_ylabel('Power (kW)'); ax.legend(fontsize=8); ax.tick_params(axis='x',rotation=25)
        fig.tight_layout(); fig.savefig(out/f'forecast_group_{j//4+1}.png',dpi=180); plt.close(fig)
    for frame,file,label in [(horizon,'lead_errors','Forecast lead (hours)'),(daily,'daily_errors','Forecast block start')]:
        fig,ax=plt.subplots(figsize=(8,4)); frame[['Weekly seasonal naive','SARIMAX','Chronos','HGB lags','HGB all']].plot(ax=ax); ax.set(xlabel=label,ylabel='RMSE (kW)'); fig.tight_layout(); fig.savefig(out/(file+'.png'),dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.5)); idx=p.index[-72:]; ax.plot(idx,p.Actual.loc[idx],label='Actual'); ax.plot(idx,p['Calibrated HGB'].loc[idx],label='HGB'); ax.fill_between(idx,lo[-72:],hi[-72:],alpha=.2,label='Calibrated interval'); ax.set_ylabel('kW'); ax.legend(); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(out/'calibrated_intervals.png',dpi=180); plt.close(fig)
    for f in ['paired_bootstrap','seasonal_sensitivity','calibrated_hgb']: print(pd.read_csv(out/(f+'.csv')).to_string(index=False))



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the improved electricity forecasting notebook as a Python script.")
    parser.add_argument('--data', default='household_power_consumption.txt')
    parser.add_argument('--out', default='outputs')
    args = parser.parse_args()
    if not Path(args.data).exists():
        if args.data != 'household_power_consumption.txt':
            parser.error('Specified dataset does not exist')
        import urllib.request, zipfile
        urllib.request.urlretrieve('https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip', 'uci_power.zip')
        with zipfile.ZipFile('uci_power.zip') as archive:
            archive.extract(args.data)
    main(args.data, args.out, quick=False, skip_chronos=False)
    run(args.out, str(Path(args.out) / 'extra_analysis'))
