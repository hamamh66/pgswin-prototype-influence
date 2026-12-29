import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,csv
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'text.color':'#19364a','axes.labelcolor':'#19364a','axes.spines.top':False,'axes.spines.right':False})
b,t,r='#27578a','#00776f','#b04c1c'
y=np.loadtxt('completed.csv',delimiter=',').reshape(2,6,10)
f,axes=plt.subplots(1,2,figsize=(6.4,2.55),layout='constrained')
for j,ax in enumerate(axes):
 ax.axhline(0,color='#9eb1b9',lw=.8)
 for i,(k,m,c,l) in enumerate([(0,'o',b,'Full − baseline'),(2,'s',t,'Full − control')]):
  d=(y[j,5]-y[j,k])*1000;ax.scatter(np.arange(7)+1+i*.13,d[:7],c=c,marker=m,s=20,label=l);ax.scatter(np.arange(7,10)+1+i*.13,d[7:],edgecolors=c,facecolors='none',marker=m,s=20)
 ax.axvspan(7.55,10.55,color='#f7ebdf',zorder=-1);ax.set(xlim=(.5,10.6),xticks=range(1,11),ylim=(-4.3,6.5),xlabel='Position in plot sequence')
 ax.set_title(['Anterior','Posterior'][j],fontweight='bold');ax.text(9,5.7,'Inferred',color=r,ha='center',fontsize=7)
 if not j:ax.set_ylabel('Dice difference × 1,000');ax.legend(loc='lower left',fontsize=7,frameon=False)
f.savefig('recovery.pdf')
v=list(csv.DictReader(open('voxel.csv')))
f,axes=plt.subplots(1,2,figsize=(6.5,2.85),layout='constrained')
for k,color,label in [('0',b,'Anterior'),('1',t,'Posterior')]:
 z=[q for q in v if q['class']==k]
 get=lambda key:np.array([float(q[key]) for q in z])
 axes[0].scatter(get('bound'),get('max_change'),s=19,c=color,marker='o' if k=='0' else 's',label=label)
 d=np.stack([get(n) for n in ['off','full','retrained']]);x=np.arange(3)+int(k)*.07
 axes[1].plot(x,d,c=color,alpha=.14,lw=.85)
 axes[1].plot(x,d.mean(1),c=color,lw=2,marker='o' if k=='0' else 's')
axes[0].plot([0,.038],[0,.038],ls='--',lw=1,color='#999');axes[0].set(xlabel='Upper bound on logit change',ylabel='Largest observed change',xlim=(0,.039),ylim=(0,.039));axes[0].legend(frameon=False)
axes[1].set(xticks=[.035,1.035,2.035],xticklabels=['Head off','Full','Retrained'],ylabel='Channel Dice')
for ax,l in zip(axes,['A   Single-prototype deletion','B   Whole-branch intervention']):ax.set_title(l,fontsize=9,weight='bold',loc='left')
f.savefig('pilot.pdf')
