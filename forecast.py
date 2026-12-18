"""Backtest weekly replenishment using only information available at order time."""
import argparse
from pathlib import Path
import numpy as np


def demo():
    rng = np.random.default_rng(31)
    day = np.arange(364)
    promo = (day % 23 < 3).astype(int)
    units = rng.poisson(55 + .07*day + 21*(day%7 >= 5) + 35*promo)
    return np.column_stack([day, promo, units])


def validate(data):
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 91:
        raise ValueError('Expected at least 91 daily rows with three columns')
    day, promo, units = data.T
    if not np.isfinite(data).all() or not np.array_equal(day, np.arange(len(day))):
        raise ValueError('Day index must start at zero and have no gaps')
    if not np.isin(promo,[0,1]).all() or (units < 0).any():
        raise ValueError('Invalid promotion flag or negative demand')


def design(day, promo):
    # Omit the first weekday indicator to avoid duplicating the intercept.
    return np.column_stack([np.ones(len(day)),day/7,promo,
                            np.eye(7)[day.astype(int)%7,1:]])


def predict(history, planned):
    day, promo, units = history.T
    coef = np.linalg.lstsq(design(day,promo),units,rcond=None)[0]
    return np.maximum(0,design(*planned.T) @ coef)


def backtest(data):
    validate(data)
    rows = []
    for t in range(84,len(data)-6,7):
        planned = data[t:t+7,:2]
        estimate = predict(data[:t],planned)
        rows.append(np.column_stack([data[t:t+7,0], data[t:t+7,2],
                                     data[t-7:t,2],estimate]))
    return np.vstack(rows)


def metrics(rows):
    errors = rows[:,2:] - rows[:,1,None]
    return np.mean(abs(errors),axis=0), np.mean(errors,axis=0)


def render(rows,out):
    import matplotlib.pyplot as plt
    mae,bias = metrics(rows)
    fig,ax = plt.subplots(figsize=(11,5.5),facecolor='#f6f6fa')
    fig.subplots_adjust(left=.09,right=.95,bottom=.16,top=.68)
    fig.text(.09,.89,'Demand forecast  /  Weekly ordering',size=21,weight='bold',color='#252346')
    fig.text(.09,.79,f'Mean absolute error per day     •     Last week   {mae[0]:.2f} units     /     Regression   {mae[1]:.2f} units',size=13)
    ax.set_facecolor('none')
    for i,(name,color) in enumerate(zip(['Actual','Last week','Regression'],
                                         ['#252346','#be6341','#007d74']),1):
        ax.plot(rows[-42:,0],rows[-42:,i],label=name,color=color,lw=2 if i!=2 else 1.3,
                linestyle='--' if i==2 else '-')
    ax.set_xlabel('Day index   /   final six complete weeks')
    ax.set_ylabel('Units')
    ax.grid(axis='y',alpha=.22)
    ax.spines[:].set_visible(False)
    ax.legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
    fig.savefig(out/'forecast.png',dpi=145)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args = parser.parse_args()
    data = np.loadtxt(args.input,ndmin=2) if args.input else demo()
    rows = backtest(data)
    args.out.mkdir(exist_ok=True,parents=True)
    np.savetxt(args.out/'predictions.txt',rows,fmt='%d %.3f %.3f %.3f',
               header='day actual prior_week regression')
    print('Days:',len(rows),'MAE and bias (prior week, model):',metrics(rows))
    render(rows,args.out)
