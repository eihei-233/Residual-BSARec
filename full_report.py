"""Standalone HTML report. Uses only the audited output of analyze_full and assess_residual."""
import argparse,json
from pathlib import Path
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parent
NAMES=['Residual','BSARec','Adaptive','Global','Attn','Freq','GRU4Rec','SASRec']
LABELS={'ML1M':'MovieLens-1M','Grocery':'Amazon Grocery'}
MEASURES=['HR@5','NDCG@5','HR@10','NDCG@10','HR@20','NDCG@20']
PROBES={'validation_mean':'两层固定为验证均值','fixed_prior':'两层恢复先验','freeze_first':'仅第一层固定均值',
        'freeze_second':'仅第二层固定均值','half_amplitude':'推理时幅度减半'}


def tab(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in head)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def report(root):
    def load(name):
        return pd.read_csv(root/(name+'.csv'))
    runs,s,pairs,gates,inter,groups=map(load,['runs','summary','paired','residual_gates','interventions','history_groups'])
    assert len(runs)==48 and (s.seeds==3).all() and len(pairs)==14 and len(inter)==30 and len(gates)==12
    parts=[]
    add=parts.append
    add('<header><span>ReChorus　 /　 BSARec　 /　 GPU 收敛实验</span><h1>约束融合权重后，推荐顺序改善了吗？</h1>')
    add('<div class="numbers">'+''.join(f'<div><strong>{value}</strong>{label}</div>' for value,label in [
        (len(runs),'独立训练'),(runs.epochs_run.sum(),'累计轮次'),(int((runs.stop=="patience").sum()),'验证集早停'),
        (f"{runs.seconds.sum()/3600:.2f}",'累计小时（含待机）')])+'</div></header>')
    add('<section><h2>01　残差门控与固定融合</h2>')
    for ds,label in LABELS.items():
        d=pairs[(pairs.dataset==ds)&(pairs.reference=='BSARec')].iloc[0]
        u=s[s.dataset==ds].set_index('model')['NDCG@20_mean']
        add(f'<h3>{label}</h3><p>Residual 的测试 NDCG@20 为 <b>{u.Residual:.5f}</b>，固定融合为 {u.BSARec:.5f}。相对变化 {d.relative_pct:+.2f}%，{int(d.wins)}/3 个种子提高。该数据集最高均值为 {u.idxmax()} 的 {u.max():.5f}。</p>')
        a=pairs[(pairs.dataset==ds)&(pairs.reference=='Adaptive')].iloc[0]
        add(f'<p>与同参数量的直接门控相比，残差版均值变化 {a.relative_pct:+.2f}%，在 {int(a.wins)}/3 个种子上领先。原版到残差版的配对区间为 [{d.low:+.5f}, {d.high:+.5f}]。</p>')
    add('<p class="note">先验频域权重 α₀ 按数据集固定。每层根据非填充历史向量的均值预测偏移，α = sigmoid(logit(α₀) + 0.5 tanh(wᵀp+b))。两层只增加 130 个可训练参数，起点与原版相同。</p></section>')
    add('<section><h2>02　全物品测试结果</h2><p>每个种子独立按验证集 NDCG@20 最大值选取权重。报告三个种子的均值与主指标样本标准差。深色数字标出列内最优均值。</p>')
    for ds,label in LABELS.items():
        u=s[s.dataset==ds].sort_values('NDCG@20_mean',ascending=False)
        add(f'<h3>{label}</h3>')
        rows=[]
        for _,r in u.iterrows():
            values=[]
            for m in MEASURES:
                z=r[m+'_mean']
                values.append(f'<b>{z:.5f}</b>' if z==u[m+'_mean'].max() else f'{z:.5f}')
            rows.append([r.model]+values+[f'{r["NDCG@20_std"]:.5f}'])
        add(tab(['模型']+MEASURES+['NDCG@20 SD'],rows))
    add('<small>Residual 有界门控，Adaptive 无界 logit 门控，Global 每层一个常数。Attn 和 Freq 分别关闭频域或注意力分支的输出。GRU4Rec 和 SASRec 来自 ReChorus。</small></section>')
    add('<section><h2>03　验证曲线与早停</h2><div id="selectors"></div><div id="curve"></div><p id="caption" class="note"></p>')
    curves={}
    for ds in LABELS:
        curves[ds]={}
        for seed in [42,43,44]:
            curves[ds][seed]={}
            for name in NAMES:
                df=pd.read_csv(root/ds/str(seed)/(name+'_dev.csv'))
                curves[ds][seed][name]=[df['NDCG@20'].round(7).tolist(),df.loss.round(6).tolist(),int(df['NDCG@20'].argmax()+1)]
    add('<details><summary>查看全部 48 次训练的选中轮次、停止轮次与测试结果</summary>')
    add(tab(['数据集','种子','模型','最佳轮','停止轮','停止原因','验证 NDCG@20','测试 NDCG@20'],[
        [r.dataset,r.seed,r.model,r.best_epoch,r.epochs_run,'早停' if r.stop=='patience' else '上限',f'{r.dev_ndcg20:.5f}',f'{r["NDCG@20"]:.5f}']
        for _,r in runs.sort_values(['dataset','seed','model']).iterrows()]))
    add('</details></section>')
    add('<section><h2>04　配对差值</h2><p>所有差值均为 Residual 减去对照模型的 NDCG@20。正值有利于残差门控。先对同一用户的三个种子求均值，再有放回重采样用户 5,000 次，取百分位区间。</p>')
    for ds,label in LABELS.items():
        add(f'<h3>{label}</h3>')
        add(tab(['对照','种子 42','种子 43','种子 44','均差','用户配对 95% 区间'],[
            [r.reference]+[f'{v:+.5f}' for v in [r.delta_42,r.delta_43,r.delta_44,r.delta]]+[f'[{r.low:+.5f}, {r.high:+.5f}]']
            for _,r in pairs[pairs.dataset==ds].iterrows()]))
    add('<small>区间以现有三组模型和用户独立抽样为条件，不包含重新训练的全部不确定性。多项比较未做校正。当前数据集曾用于先前的短训练探索。</small></section>')
    add('<section><h2>05　推理时的门控消融</h2><p>保持训练好的残差模型其他权重不变，替换一层或两层的门控。下表为三个种子平均的原始得分减替换后得分。正值表示保留原始门控更好。</p>')
    add(tab(['干预方式']+list(LABELS.values()),[[label]+[f"{inter[(inter.dataset==ds)&(inter.condition==key)].original_minus_altered.mean():+.6f}" for ds in LABELS] for key,label in PROBES.items()]))
    for ds,label in LABELS.items():
        temp=inter[(inter.dataset==ds)&(inter.condition=='validation_mean')]
        add(f'<p>{label} 冻结两层后，{temp.rank_changed.mean():.1%} 的用户目标名次改变，保留动态门控的平均得分差只有 {temp.original_minus_altered.mean():+.6f}。全物品名次改变不一定影响前 20 位。</p>')
    add('<p class="note">重新训练不同结构会同时改变骨干参数和验证集选中的轮次。把已训练模型的门控冻结，只检验推理阶段的影响。两种实验回答的问题不同。</p>')
    add('<h3>各层真实使用的频域权重</h3><p>分位数与标准差在每个种子内按测试用户计算，随后跨种子平均。</p>')
    g=gates.groupby(['dataset','layer']).mean(numeric_only=True).reset_index()
    add(tab(['数据集','层','先验','用户均值','用户 SD','P05','P95','理论边界'],[
        [r.dataset,int(r.layer),.3 if r.dataset=='ML1M' else .7]+[f'{r[k]:.4f}' for k in ['mean','sd','q05','q95']]+[f'[{r.low_bound:.3f}, {r.high_bound:.3f}]']
        for _,r in g.iterrows()]))
    add('</section><section><h2>06　按交互历史分组</h2><p>按测试前的完整历史长度分三组，分位点处相同长度的用户放在同一组。实际模型最多输入最近 50 条，以下为测试 NDCG@20。</p>')
    hp=load('history_paired')
    rows=[]
    for (ds,lo,hi),group in groups.groupby(['dataset','min_history','max_history']):
        u=group.set_index('model').ndcg20
        pair=hp[(hp.dataset==ds)&(hp.min_history==lo)].iloc[0]
        rows.append([ds,f'{lo}–{hi}',group.users.iloc[0],f'{u.BSARec:.5f}',f'{u.Adaptive:.5f}',f'{u.Residual:.5f}',f'{u.Residual-u.BSARec:+.5f}',f'[{pair.low:+.5f}, {pair.high:+.5f}]'])
    add(tab(['数据集','历史长度','人数','BSARec','Adaptive','Residual','差值','用户配对 95% 区间'],rows))
    gm=hp[hp.dataset=='Grocery'].sort_values('min_history')
    top=gm.iloc[-1]
    if gm.weighted_delta.sum()>0 and 0<top.weighted_delta<=gm.weighted_delta.sum():
        add(f'<p class="note">在 Grocery 中，历史至少 {top.min_history} 条的用户占 {top.users/gm.users.sum():.1%}，按人数加权后贡献了总体净增量的 {top.weighted_delta/gm.weighted_delta.sum():.1%}。分组为探索性分析，不能将这一阈值直接套用到其他数据集。</p>')
    add('</section><section><h2>07　实验口径</h2><p>RTX 4060 Laptop GPU，FP32，历史窗口 50，嵌入 64，两层，Adam 学习率 0.0005，批量 256，BSA 两路 Dropout 均为 0.5。按作者训练前缀构造样本，保留空历史。每轮验证，NDCG@20 连续 10 轮未严格提高时早停，至多 200 轮。</p><p>MovieLens-1M 采用原文表 6 的 α₀=0.3、c=9、4 头。Grocery 原文没有配置，沿用 Beauty 的 α₀=0.7、c=5、1 头。全物品排序排除填充及全部已见项，并列按最差名次。所有模型统一数据和损失，基线未各自调优。</p><p><a href="https://arxiv.org/abs/2312.10325">原文</a>　<a href="https://github.com/yehjin-shin/BSARec">作者实现</a>　<a href="https://github.com/THUwangcy/ReChorus">ReChorus</a></p></section>')
    return (ROOT/'dashboard_template.html').read_text(encoding='utf8').replace('%%CONTENT%%',''.join(parts)).replace('%%CURVES%%',json.dumps(curves))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='results/converged')
    root=ROOT/parser.parse_args().out
    (ROOT/'收敛实验.html').write_text(report(root),encoding='utf-8')

