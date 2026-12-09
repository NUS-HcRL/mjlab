"""Draw the verified checkpoint inheritance chain; no training or simulation."""
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

out=Path(__file__).resolve().parents[1]/'docs/figures'
out.mkdir(exist_ok=True)
font_path=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC'],text=True)
font_manager.fontManager.addfont(font_path)
font=font_manager.FontProperties(fname=font_path).get_name()
plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'pdf.fonttype':42,
                     'svg.fonttype':'path','savefig.facecolor':'#F7F9FC'})

stages=[
    ('从零 → base',0,39999,'约 4.0 万轮','PPO＋在线 AMP；原有安全奖励与推力课程','#3D6CB1'),
    ('ft1 ～ ft3',39999,50996,'约 1.1 万轮','子步接触峰值、脆弱部位阈值、真实接管状态','#238E8A'),
    ('ft4 ～ ft6',50996,66993,'约 1.6 万轮','补充走路推倒／滑倒／绊倒，对齐摩擦与剩余推力','#3B9D65'),
    ('ft7 ～ ft8',66993,78991,'约 1.2 万轮','增加防劈叉惩罚，并提高惩罚权重','#BE8A25'),
    ('ft11 ～ ft12',78991,90989,'约 1.2 万轮','身体包络与脚踝高度约束；加强后退绊倒采样','#D3714E'),
    ('ft12pads3',90989,93000,'约 0.2 万轮¹','护具承撞顺序、上臂几何、上身过早接触惩罚','#8658AE'),
]
fig=plt.figure(figsize=(14,10.2),facecolor='#F7F9FC')
fig.text(.055,.951,'base → ft12pads3：分阶段修改与续训',fontsize=23,weight='bold',color='#14283E')
fig.text(.055,.910,'最终选用 checkpoint 93000  ·  base 后累计约 5.3 万轮训练迭代',fontsize=14,color='#52647A')

ax=fig.add_axes([.065,.714,.86,.15]);ax.set_facecolor('#F7F9FC')
for i,(_,start,end,_,_,color) in enumerate(stages):
    ax.barh(0,end-start,left=start,height=.30,color=color,edgecolor='#F7F9FC',linewidth=2)
    if i<5:ax.text((start+end)/2,0,str(i+1),ha='center',va='center',color='white',weight='bold',fontsize=12)
ax.barh(0,94988-93000,left=93000,height=.30,color='none',edgecolor='#9AA7B5',hatch='////',linewidth=1)
ax.scatter([39999,93000],[0,0],s=[48,65],color=['#14283E','#8658AE'],zorder=4)
ax.annotate('base 39999',xy=(39999,.16),xytext=(39999,.59),ha='center',fontsize=11,
            color='#14283E',arrowprops=dict(arrowstyle='-',color='#65788C',lw=1))
ax.annotate('选用 93000',xy=(93000,.16),xytext=(85800,.59),ha='center',fontsize=11,weight='bold',
            color='#75459F',arrowprops=dict(arrowstyle='-',color='#8658AE',lw=1))
ax.annotate('94988\n整轮末端¹',xy=(94988,-.16),xytext=(100500,-.35),ha='center',va='top',fontsize=10,
            color='#68798C',arrowprops=dict(arrowstyle='-',color='#9AA7B5',lw=1))
ax.set(xlim=(-1000,103000),ylim=(-.72,.85),yticks=[],xticks=[0,20000,40000,60000,80000],
       xticklabels=['0','2 万','4 万','6 万','8 万'])
ax.tick_params(axis='x',length=0,labelsize=10,colors='#65788C',pad=4)
for spine in ax.spines.values():spine.set_visible(False)
ax.plot([39999,93000],[-.30,-.30],color='#596A7E',lw=1)
ax.text((39999+93000)/2,-.43,'分段微调累计约 5.3 万轮',ha='center',va='center',fontsize=11,color='#52647A')

fig.text(.065,.684,'阶段',fontsize=11,color='#68798C')
fig.text(.251,.684,'检查点编号',fontsize=11,color='#68798C')
fig.text(.433,.684,'新增训练量',fontsize=11,color='#68798C')
fig.text(.567,.684,'主要训练内容／本阶段调整',fontsize=11,color='#68798C')
for i,(name,start,end,count,description,color) in enumerate(stages):
    y=.620-i*.073
    card=FancyBboxPatch((.055,y-.020),.89,.061,boxstyle='round,pad=0.007,rounding_size=0.008',
                       transform=fig.transFigure,facecolor='white',edgecolor='#E5EAF1',lw=.9)
    fig.add_artist(card)
    fig.text(.069,y+.009,str(i+1),color=color,fontsize=13,weight='bold',va='center')
    fig.text(.095,y+.009,name,color='#20364D',fontsize=12,weight='bold',va='center')
    fig.text(.251,y+.009,f'{start} → {end}',color='#4B5F75',fontsize=11,va='center')
    fig.text(.433,y+.009,count,color=color,fontsize=12,weight='bold',va='center')
    fig.text(.567,y+.009,description,color='#30475E',fontsize=11,va='center')

fig.text(.065,.175,'微调方式：冻结 AMP 判别器＋小学习率＋KL 约束；训练、测试、调整后继续。',
         fontsize=11,color='#30475E')
fig.text(.065,.135,'¹ Pads3 整轮训练 4000 轮，末端为 94988；最佳策略选在 93000，继承链计入约 2000 轮。',
         fontsize=10,color='#68798C')
fig.text(.065,.106,'图示沿最终策略的实际继承链：ft8 → ft11 → ft12；ft9、ft10 未进入这条链。',
         fontsize=10,color='#68798C')
fig.text(.065,.077,'轮数按训练迭代／检查点编号统计；各微调阶段前 300 轮冻结 actor，因此不等于 actor 参数更新次数。',
         fontsize=10,color='#68798C')
for suffix in ('png','pdf','svg'):
    path=out/f'ft12pads3_training_timeline.{suffix}'
    fig.savefig(path,dpi=180,bbox_inches='tight',pad_inches=.25)
    if suffix=='svg':
        path.write_text('\n'.join(line.rstrip() for line in path.read_text().splitlines())+'\n')
plt.close(fig)
print(out/'ft12pads3_training_timeline.png')
